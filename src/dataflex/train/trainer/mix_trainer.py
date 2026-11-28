# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dynamic mixture: a component re-decides the per-domain sampling proportions.

Unlike selection, which narrows the dataset to a set of indices, mixing rebuilds
the dataset from its per-domain sources -- hence `WHOLE_DATASET` rather than an
index list. Two components need more than the proportions: DoReMi weights the loss
per domain (`compute_loss`), and ODM attributes a bandit reward per batch
(`training_step`).
"""

import functools
import os
from typing import Any, List, Optional

import torch
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
from torch.utils.data import DataLoader, RandomSampler
from transformers.trainer_pt_utils import LengthGroupedSampler
from transformers.trainer_utils import has_length, seed_worker
from transformers.utils import is_datasets_available
from typing_extensions import override

# Registers the built-in mixers into REGISTRY as a side effect.
import dataflex.train.mixer  # noqa: F401
from dataflex.core.registry import REGISTRY
from dataflex.train.hooks import WHOLE_DATASET, DataflexTrainerMixin, group_by_length_requested, performance_scope
from dataflex.utils.fused_loss import causal_per_token_loss
from dataflex.utils.load_component import load_component
from dataflex.utils.logging import logger


if is_datasets_available():
    import datasets


class MixTrainer(DataflexTrainerMixin, CustomSeq2SeqTrainer):
    def __init__(self, finetuning_args, processor=None, gen_kwargs=None, model_args=None, **kwargs):
        self.mixture_manager = kwargs.pop("mixture_manager", None)
        self.mixer = None
        self._last_batch = None
        self._last_doremi_loss_update = None

        # The pt stage passes `model_args`, the sft stage passes `gen_kwargs`.
        if gen_kwargs is None and model_args is not None:
            super().__init__(finetuning_args=finetuning_args, processor=processor, model_args=model_args, **kwargs)
        else:
            super().__init__(finetuning_args=finetuning_args, processor=processor, gen_kwargs=gen_kwargs, **kwargs)

        if not self.finetuning_args.static_mix and self.mixture_manager is not None:
            name = finetuning_args.component_name
            # Params of the mixer (can substitute ${output_dir})
            sel_params = load_component(
                'mixers',
                finetuning_args.components_cfg_file,
                name,
                runtime_vars={}
            )
            sel_params["mixture_manager"] = self.mixture_manager
            runtime = dict(
                dataset=self.train_dataset,
                eval_dataset=self.eval_dataset,
                accelerator=self.accelerator,
                data_collator=self.data_collator,
                output_dir=self.args.output_dir,  # for weight logging
            )
            self.mixer = REGISTRY.build("mixer", name, runtime=runtime, cfg=sel_params)
            logger.info(f"[Dataflex] mixer={name}, params={sel_params}")
        elif self.mixture_manager is not None:
            logger.info("[Dataflex] Using static mix proportions during training.")
        else:
            logger.info("[Dataflex] No mixture manager available, using standard training.")

        # SFT data mixer: dynamic MoE
        if getattr(finetuning_args, 'freeze_gate', False):
            frozen_count = 0
            for name_p, param in self.model.named_parameters():
                if "gate" in name_p:
                    param.requires_grad = False
                    frozen_count += 1
            logger.info(f"[Dataflex] Froze {frozen_count} gate parameters (freeze_gate=True)")

        logger.info("[Dataflex] MixTrainer initialized")

    # ------------------------------------------------------------------
    # Schedule
    # ------------------------------------------------------------------

    @property
    def _total_train_batch_size(self) -> int:
        return self.get_total_train_batch_size(self.args)

    def _steps_for_one_pass(self) -> int:
        """Optimizer steps to cover the combined source datasets once."""
        source_size = sum(len(d) for d in self.mixture_manager.sources.values())
        steps_per_epoch = max(1, source_size // self._total_train_batch_size)
        return int(steps_per_epoch * self.args.num_train_epochs)

    def _independent_doremi_plan_steps(self) -> Optional[int]:
        """Optional finite-plan lifetime, independent of loss-weight updates.

        Algorithm 1 samples uniformly throughout Stage 2. Its per-step alpha
        update therefore does not require replacing the input sampling plan.
        Keep the legacy schedule unless this explicit override is supplied.
        """
        value = os.getenv("DATAFLEX_DOREMI_PLAN_STEPS")
        if value is None:
            return None
        if (
            self.finetuning_args.static_mix
            or getattr(self.mixer, "scoring_timing", None) != "same_step"
            or not hasattr(self.mixer, "get_current_doremi_weights")
        ):
            raise ValueError("DATAFLEX_DOREMI_PLAN_STEPS requires same-step DoReMi")
        if self.mixture_manager.sample_rule not in {"mixture", "uniform"}:
            raise ValueError("independent DoReMi plans require uniform domain sampling")
        if value == "full":
            budget = self.dataflex_step_budget()
            if budget is None or budget <= 0:
                raise ValueError("a full DoReMi plan requires a positive training budget")
            return budget
        try:
            steps = int(value)
        except ValueError as error:
            raise ValueError("DATAFLEX_DOREMI_PLAN_STEPS must be positive or 'full'") from error
        if steps <= 0:
            raise ValueError("DATAFLEX_DOREMI_PLAN_STEPS must be positive or 'full'")
        return steps

    def _streaming_mixture_enabled(self) -> bool:
        return (
            os.getenv("DATAFLEX_STREAMING_MIXTURE", "0") == "1"
            and getattr(self, "mixture_manager", None) is not None
            and not group_by_length_requested(getattr(self, "args", None))
        )

    def _draw_mixture_plan(self, steps: int) -> None:
        self.train_dataset = self.mixture_manager.rebuild(
            num_samples=self._total_train_batch_size * steps
        )
        self._dataflex_plan_build_count = getattr(self, "_dataflex_plan_build_count", 0) + 1

    def _ensure_initial_snapshot(self) -> None:
        """Draw the opening snapshot if it has not been drawn yet.

        `loader.py` hands this trainer a `None` train_dataset on purpose: the
        first snapshot's size depends on the total batch size, which is not known
        until `train()` has resolved `_train_batch_size`. So the draw happens on
        the first dataloader request rather than in `__init__`.
        """
        if self.train_dataset is not None or self.mixture_manager is None:
            return

        self.print_mixture_info()
        fa = self.finetuning_args
        independent_steps = self._independent_doremi_plan_steps()
        if self._streaming_mixture_enabled() and not fa.static_mix:
            if independent_steps is not None or getattr(self.mixer, "scoring_timing", None) == "same_step":
                if hasattr(self.mixer, "get_current_doremi_weights"):
                    k = len(self.mixture_manager.names)
                    self.mixture_manager.set_proportions([1.0 / k] * k)
            logger.info("[Dataflex] Using O(K) streaming mixture sampler without finite snapshot rebuilds.")
            return
        if independent_steps is not None:
            k = len(self.mixture_manager.names)
            self.mixture_manager.set_proportions([1.0 / k] * k)
            steps = independent_steps
            logger.info(f"[Dataflex] Independent uniform DoReMi plan: {steps} optimizer steps.")
        elif fa.static_mix:
            logger.info("[Dataflex] Initial static mix data with initial mixture proportions.")
            steps = fa.train_step if fa.train_step > 0 else self._steps_for_one_pass()
        else:
            logger.info("[Dataflex] Initial warmup data with initial mixture proportions.")
            steps = fa.warmup_step
        self._draw_mixture_plan(steps)

    @override
    def dataflex_step_budget(self) -> Optional[int]:
        fa = self.finetuning_args
        if self.mixture_manager is None:
            return None

        if fa.train_step > 0:
            return fa.train_step

        # update_times < 0 means "keep re-mixing until training ends".
        if fa.static_mix or fa.update_times < 0:
            return self._steps_for_one_pass()

        return fa.warmup_step + fa.update_step * fa.update_times

    @override
    def dataflex_next_indices(self, model, step_id: int) -> Optional[Any]:
        if getattr(self, "_doremi_prefetched_boundary", None) == step_id:
            self._doremi_prefetched_boundary = None
            return None
        # The plan and CPU requests were prepared after the previous forward.
        # Consume them at the original boundary without a second policy update
        # or a reset that would throw away the prefetched batches.
        if getattr(self, "_odm_prefetched_boundary", None) == step_id:
            self._odm_prefetched_boundary = None
            return None
        fa = self.finetuning_args
        if fa.static_mix or self.mixer is None or step_id == 0:
            return None
        if step_id >= self.state.max_steps:
            return None

        independent_steps = self._independent_doremi_plan_steps()
        if independent_steps is not None:
            at_boundary = step_id % independent_steps == 0
        else:
            at_boundary = step_id == fa.warmup_step or (
                step_id > fa.warmup_step and (step_id - fa.warmup_step) % fa.update_step == 0
            )
        if not at_boundary:
            return None

        self.accelerator.wait_for_everyone()
        if os.getenv("DATAFLEX_EMPTY_CACHE_ON_UPDATE", "0") == "1" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

        update_times = (step_id // independent_steps if independent_steps is not None
                        else (step_id - fa.warmup_step) // fa.update_step + 1)
        logger.info(f"[Dataflex] Model training paused, starting the {update_times}th dynamic data mixture...")

        # DoReMi compares per-token losses on a real batch, so the mixer needs one.
        # A planning boundary has no batch of its own; the last one trained on is
        # the closest thing, and it is what the vendored loop passed too.
        if getattr(self.mixer, "scoring_timing", "boundary") == "same_step":
            # Loss-space updates now happen on the incoming live batch before
            # backward.  This opt-in protocol must not also score the preceding
            # batch after its optimizer update (the legacy boundary protocol).
            k = len(self.mixture_manager.names)
            probs = [1.0 / k] * k
        else:
            batch = self._last_batch
            probs = self.mixer.mix(
                model=model,
                step_id=step_id,
                batch=batch,
                # BatchEncoding is a UserDict, not a built-in dict.
                domain_ids=batch.get('domain_id') if hasattr(batch, 'get') else None,
                data_collator=self.data_collator,
                dataset=self.train_dataset,
            )

        self.mixture_manager.set_proportions(probs)
        streaming_sampler = getattr(self, "_dataflex_streaming_sampler", None)
        if streaming_sampler is not None:
            streaming_sampler.update_proportions(self.mixture_manager._current_probs())
            if self.accelerator.is_main_process:
                logger.info(
                    f"[Dataflex] Updated streaming mixture proportions in-place at step {step_id} (no iterator reset)."
                )
                self.print_mixture_info()
            return None

        steps = (min(independent_steps, self.state.max_steps - step_id)
                 if independent_steps is not None else fa.update_step)
        self._draw_mixture_plan(steps)
        if self.accelerator.is_main_process:
            logger.info(
                f"[Dataflex] Updated dataloader at step {step_id}, new mixture proportions generated."
            )
            self.print_mixture_info()
        return WHOLE_DATASET

    # ------------------------------------------------------------------
    # Loss space
    # ------------------------------------------------------------------

    def _odm_forward_prefetch_enabled(self):
        return os.getenv("DATAFLEX_ODM_FORWARD_PREFETCH", "0") == "1"

    def _doremi_forward_prefetch_enabled(self):
        return os.getenv("DATAFLEX_DOREMI_FORWARD_PREFETCH", "0") == "1"

    def _validate_doremi_forward_prefetch(self):
        if self._independent_doremi_plan_steps() is None:
            raise ValueError("DoReMi forward prefetch requires an independent same-step uniform plan")
        if self.args.gradient_accumulation_steps != 1 or self.args.n_gpu > 1:
            raise ValueError("DoReMi forward prefetch requires accumulation=1 and one GPU per process")
        if str(self.accelerator.distributed_type).split(".")[-1] not in {"NO", "MULTI_GPU", "MULTI_CPU"}:
            raise ValueError("DoReMi forward prefetch supports single-process or DDP training")
        if os.getenv("DATAFLEX_REUSE_MIXTURE_LOADER", "0") != "1" or getattr(self, "_dataflex_reusable_loader", None) is None:
            raise ValueError("DoReMi forward prefetch requires the reusable mixture loader")

    def _doremi_prepare_after_forward(self, model):
        if not getattr(self, "_doremi_in_training_step", False):
            return
        window = self._independent_doremi_plan_steps()
        boundary = int(self.state.global_step) + 1
        if boundary >= self.state.max_steps or boundary % window:
            return
        from dataflex.train.data.forward_prefetch import prime_cpu_workers
        with performance_scope("doremi_forward_cpu_prefetch"):
            # Alpha was already updated from this forward. Uniform Stage-2
            # input plans do not depend on alpha; preserve the original draw
            # and boundary while queuing CPU tasks before backward.
            changed = self.dataflex_next_indices(model, boundary)
            if changed is not WHOLE_DATASET:
                raise RuntimeError("expected a new independent DoReMi plan")
            self._dataflex_open_stage(None)
            prime_cpu_workers(self._dataflex_iterator.dataloader)
            self._doremi_prefetched_boundary = boundary
            self._doremi_forward_prefetch_count = getattr(self, "_doremi_forward_prefetch_count", 0) + 1

    def _validate_odm_forward_prefetch(self):
        from dataflex.train.mixer.odm_mixer import ODMMixer
        if self.finetuning_args.static_mix or not isinstance(self.mixer, ODMMixer):
            raise ValueError("DATAFLEX_ODM_FORWARD_PREFETCH requires dynamic ODM")
        if self.args.gradient_accumulation_steps != 1 or self.args.n_gpu > 1:
            raise ValueError("ODM forward prefetch currently requires accumulation=1 and one GPU per process")
        if str(self.accelerator.distributed_type).split(".")[-1] not in {"NO", "MULTI_GPU", "MULTI_CPU"}:
            raise ValueError("ODM forward prefetch currently supports single-process or DDP training")
        if os.getenv("DATAFLEX_REUSE_MIXTURE_LOADER", "0") != "1":
            raise ValueError("ODM forward prefetch requires DATAFLEX_REUSE_MIXTURE_LOADER=1")
        if getattr(self, "_dataflex_reusable_loader", None) is None:
            raise ValueError("ODM forward prefetch requires the reusable mixture loader (seedable sampler)")

    def _odm_prepare_after_forward(self, model, inputs, loss):
        if not getattr(self, "_odm_in_training_step", False):
            return
        boundary = int(self.state.global_step) + 1
        fa = self.finetuning_args
        due = boundary == fa.warmup_step or (
            boundary > fa.warmup_step and (boundary - fa.warmup_step) % fa.update_step == 0
        )
        if not due or boundary >= self.state.max_steps:
            return
        self._validate_odm_forward_prefetch()
        from dataflex.train.data.forward_prefetch import prime_cpu_workers
        with performance_scope("odm_forward_feedback_prefetch"):
            # Accumulation=1 and one device per process make compute_loss and
            # training_step's detached reporting loss identical. Keep the
            # original first-domain/last-local-batch feedback protocol.
            self._record_odm_feedback(inputs, loss)
            self._last_batch = inputs
            changed = self.dataflex_next_indices(model, boundary)
            if changed is not WHOLE_DATASET:
                raise RuntimeError("expected a new ODM window after forward feedback")
            self._dataflex_open_stage(None)
            prime_cpu_workers(self._dataflex_iterator.dataloader)
            self._odm_prefetched_boundary = boundary
            self._odm_forward_prefetch_count = getattr(self, "_odm_forward_prefetch_count", 0) + 1

    def _record_odm_feedback(self, inputs, loss):
        if getattr(self, "_odm_window_recorded_microbatch", False):
            self._odm_window_recorded_microbatch = False
            return
        if (
            not self.finetuning_args.static_mix
            and self.mixer is not None
            and hasattr(self.mixer, 'update_batch_info')
        ):
            domain_id = inputs.get('domain_id') if hasattr(inputs, 'get') else None
            if domain_id is None:
                return
            if getattr(self.mixer, "feedback_mode", "last_batch") == "window" and hasattr(
                self.mixer, "accumulate_window_feedback"
            ):
                loss_t = loss.detach() if torch.is_tensor(loss) else torch.tensor([float(loss)])
                dom_t = domain_id.detach() if torch.is_tensor(domain_id) else torch.tensor([int(domain_id)], device=loss_t.device)
                self.mixer.accumulate_window_feedback(loss_t, dom_t)
                return
            if torch.is_tensor(loss) and hasattr(self.mixer, "record_batch_tensors"):
                dom_t = (
                    domain_id.detach()
                    if torch.is_tensor(domain_id)
                    else torch.tensor([int(domain_id)], device=loss.device, dtype=torch.long)
                )
                if dom_t.numel() > 0:
                    self.mixer.record_batch_tensors(loss, dom_t)
                return
            if torch.is_tensor(domain_id):
                domain_id = int(domain_id.view(-1)[0].item()) if domain_id.numel() else None
            if domain_id is not None:
                self.mixer.update_batch_info(float(loss.detach().float().cpu()), domain_id)

    @override
    def training_step(self, model, inputs, num_items_in_batch=None):
        self._odm_in_training_step = self._odm_forward_prefetch_enabled()
        self._doremi_in_training_step = self._doremi_forward_prefetch_enabled()
        self._odm_window_recorded_microbatch = False
        try:
            if self._odm_in_training_step:
                self._validate_odm_forward_prefetch()
            if self._doremi_in_training_step:
                self._validate_doremi_forward_prefetch()
            loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        finally:
            self._odm_in_training_step = False
            self._doremi_in_training_step = False

        # Remember the batch for the next planning boundary.
        self._last_batch = inputs

        # ODM attributes its bandit reward per batch, which needs the loss and the
        # batch's domain together -- a pairing only `training_step` sees.
        if getattr(self, "_odm_prefetched_boundary", None) != int(self.state.global_step) + 1:
            self._record_odm_feedback(inputs, loss)

        return loss

    @override
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """DoReMi weights the loss by the sample's domain; ODM window mode accumulates per-sample losses."""
        is_doremi = (
            self.mixer is not None
            and hasattr(self.mixer, 'get_current_doremi_weights')
            and not self.finetuning_args.static_mix
        )
        if not is_doremi:
            odm_window = (
                self.mixer is not None
                and not self.finetuning_args.static_mix
                and getattr(self.mixer, "feedback_mode", "last_batch") == "window"
                and hasattr(self.mixer, "accumulate_window_feedback")
            )
            ado_active = (
                self.mixer is not None
                and not self.finetuning_args.static_mix
                and hasattr(self.mixer, "observe_step_losses")
            )
            explicit_fused_ce = os.getenv("DATAFLEX_FUSED_CE", "").strip().lower() in {"triton", "chunked"}
            base_model = getattr(model, "module", model)
            if (
                (odm_window or ado_active or explicit_fused_ce)
                and hasattr(inputs, "get")
                and inputs.get("labels") is not None
                and (not (odm_window or ado_active) or inputs.get("domain_id") is not None)
                and getattr(self, "label_smoother", None) is None
                and not getattr(self.finetuning_args, "use_asft_loss", False)
                and hasattr(base_model, "config")
            ):
                domain_ids = inputs.get("domain_id")
                labels = inputs["labels"]
                model_inputs = {k: v for k, v in inputs.items() if k not in {"domain_id", "labels"}}
                outputs = model(**model_inputs)
                logits = getattr(outputs, "logits", None)
                if logits is not None:
                    per_token_loss, valid_mask = causal_per_token_loss(logits, labels)
                    if domain_ids is not None and model.training and torch.is_grad_enabled():
                        if odm_window or ado_active:
                            per_sample_loss = per_token_loss.sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)
                        if odm_window:
                            self.mixer.accumulate_window_feedback(per_sample_loss.detach(), domain_ids)
                            self._odm_window_recorded_microbatch = True
                        if ado_active:
                            self.mixer.observe_step_losses(
                                per_sample_loss.detach(),
                                domain_ids,
                                step_id=int(self.state.global_step),
                            )
                    if num_items_in_batch is not None:
                        denom = (
                            num_items_in_batch.to(per_token_loss.device)
                            if torch.is_tensor(num_items_in_batch)
                            else float(num_items_in_batch)
                        )
                        loss = per_token_loss.sum() / denom
                    else:
                        loss = per_token_loss.sum() / valid_mask.sum().clamp(min=1)
                    if self._odm_forward_prefetch_enabled():
                        self._odm_prepare_after_forward(model, inputs, loss)
                    return (loss, outputs) if return_outputs else loss

            result = super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
            if self._odm_forward_prefetch_enabled():
                self._odm_prepare_after_forward(model, inputs, result[0] if return_outputs else result)
            return result

        domain_ids = inputs.get('domain_id')
        if domain_ids is None:
            logger.warning("[DoremiMixer] No domain_id in batch, using standard loss computation")
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        # Keep labels even when no label smoother is configured.  Previously
        # that common case silently returned the unweighted scalar model loss.
        # Also keep the input batch intact for scoring at the next boundary.
        model_inputs = {k: v for k, v in inputs.items() if k != "domain_id"}
        labels = model_inputs.get("labels")
        if labels is None:
            return super().compute_loss(
                model, model_inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        # The unreduced CE below is the only loss calculation needed.  Asking
        # the model for a scalar CE as well materializes another large loss op.
        with performance_scope("proxy_train_forward"):
            outputs = model(**{k: v for k, v in model_inputs.items() if k != "labels"})

        logits = getattr(outputs, "logits", None)
        if logits is None:
            # Nothing to reduce per sample; report the model's own loss unweighted.
            raise ValueError("DoReMi requires model logits to form per-domain token losses")

        per_token_loss, valid_mask = self.mixer.per_token_loss_from_logits(logits, labels)

        step_id = int(self.state.global_step)
        fa = self.finetuning_args
        due = step_id >= fa.warmup_step and (step_id - fa.warmup_step) % fa.update_step == 0
        if (
            getattr(self.mixer, "scoring_timing", "boundary") == "same_step"
            and model.training and torch.is_grad_enabled() and due
            and self._last_doremi_loss_update != step_id
        ):
            # Both A/B paths score the SAME parameter snapshot and batch, before
            # applying the updated alpha to this backward pass.  Only the reuse
            # path skips an extra proxy forward; it never reuses a pre-update
            # cache for post-update boundary scoring.
            reuse = self.mixer.reuse_proxy_loss and self.mixer.can_reuse_proxy_loss(model)
            self.mixer.mix(
                model=model, step_id=step_id, batch=model_inputs, domain_ids=domain_ids,
                proxy_token_losses=per_token_loss.detach() if reuse else None,
                valid_mask=valid_mask.detach() if reuse else None,
            )
            self._last_doremi_loss_update = step_id

        if self.label_smoother is not None:
            # HF LabelSmoother returns a scalar, so calling it directly loses
            # the domain dimension.  Use its epsilon with fused unreduced CE.
            epsilon = float(getattr(self.label_smoother, "epsilon", 0.0))
            per_token_loss, _ = self.mixer.per_token_loss_from_logits(
                logits, labels, label_smoothing=epsilon
            )

        per_sample_loss = per_token_loss.sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)
        if hasattr(self.mixer, "get_domain_weights_tensor"):
            domain_weights_tensor = self.mixer.get_domain_weights_tensor(
                per_sample_loss.device, per_sample_loss.dtype
            )
        else:
            domain_weights = self.mixer.get_current_doremi_weights()
            domain_weights_tensor = torch.tensor(
                domain_weights, dtype=per_sample_loss.dtype, device=per_sample_loss.device
            )
        domain_ids = domain_ids.to(device=per_sample_loss.device, dtype=torch.long).reshape(-1)
        sample_weights = domain_weights_tensor[domain_ids]
        weighted_loss = (per_sample_loss * sample_weights).mean()

        if self.accelerator.is_main_process and torch.rand(1).item() < 0.01:  # ~1% of steps
            logger.info(
                f"[DoremiMixer] Loss reweighting - domain_weights: {self.mixer.get_current_doremi_weights()}, "
                f"sample mean loss: {per_sample_loss.mean().item():.4f}, "
                f"weighted loss: {weighted_loss.item():.4f}"
            )

        if self._doremi_forward_prefetch_enabled():
            self._doremi_prepare_after_forward(model)
        return (weighted_loss, outputs) if return_outputs else weighted_loss

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    @override
    def train(self, *args, **kwargs):
        try:
            out = super().train(*args, **kwargs)
        finally:
            if self.mixer is not None and hasattr(self.mixer, "flush_weight_logs"):
                self.mixer.flush_weight_logs()
        if self.mixer is not None and hasattr(self.mixer, 'save_average_weights'):
            if self.accelerator.is_main_process:
                logger.info("[Dataflex] Saving DoReMi average weights for Step 2...")
                self.mixer.save_average_weights(self.args.output_dir)
                logger.info("[Dataflex] DoReMi Step 2 complete. Use the saved average weights for Step 2.")
        return out

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    @override
    def _get_train_sampler(self, train_dataset=None) -> Optional[torch.utils.data.Sampler]:
        if train_dataset is None:
            train_dataset = self.train_dataset
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(train_dataset)
        if train_dataset is None or not has_length(train_dataset):
            return None

        if group_by_length_requested(self.args):
            if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
                lengths = (
                    train_dataset[self.args.length_column_name]
                    if self.args.length_column_name in train_dataset.column_names
                    else None
                )
            else:
                lengths = None
            model_input_name = (
                self.processing_class.model_input_names[0] if self.processing_class is not None else None
            )
            return LengthGroupedSampler(
                self.args.train_batch_size * self.args.gradient_accumulation_steps,
                dataset=train_dataset,
                lengths=lengths,
                model_input_name=model_input_name,
            )

        return RandomSampler(train_dataset)

    @override
    def get_train_dataloader(self, indices: Optional[List[int]] = None) -> DataLoader:
        """Training DataLoader over the current mixture snapshot or O(K) stream."""
        self._ensure_initial_snapshot()
        if (
            indices is None
            and not getattr(self.finetuning_args, "static_mix", False)
            and self._streaming_mixture_enabled()
        ):
            from dataflex.train.data.streaming_mixture import streaming_mixture_dataloader
            return streaming_mixture_dataloader(self)
        if (
            os.getenv("DATAFLEX_REUSE_MIXTURE_LOADER", "0") == "1"
            and indices is None
            and not group_by_length_requested(self.args)
        ):
            from dataflex.train.data.reusable_mixture import reusable_mixture_dataloader
            reusable = reusable_mixture_dataloader(self)
            if reusable is not None:
                return reusable
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        if indices is not None:
            train_dataset = torch.utils.data.Subset(train_dataset, indices)

        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        if self.mixer is not None:
            self.mixer.data_collator = data_collator

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler(train_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            if self.args.dataloader_num_workers > 0:
                # seed_worker takes (worker_id, num_workers, rank); DataLoader only passes worker_id.
                dataloader_params["worker_init_fn"] = functools.partial(
                    seed_worker,
                    num_workers=self.args.dataloader_num_workers,
                    rank=self.args.process_index,
                )
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def print_mixture_info(self, prefix: str = "[Dataflex]"):
        """Log the mixer's current sampling proportions."""
        if self.mixture_manager is None:
            logger.info(f"{prefix} No mixture manager available")
            return

        rule = self.mixture_manager.sample_rule
        probs = self.mixture_manager._current_probs()
        sources = self.mixture_manager.names

        labels = {
            "mixture": "Mixture proportions",
            "stratified": "Stratified proportions (by dataset size)",
            "uniform": "Uniform proportions",
        }
        label = labels.get(rule, f"Proportions (rule={rule})")
        logger.info(f"{prefix} {label}: {probs} | sources={sources}")
