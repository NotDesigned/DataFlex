from dataflex.core.registry import register_mixer
from dataflex.utils.fused_loss import causal_per_token_loss
from dataflex.utils.logging import logger
from dataflex.train.hooks import performance_scope
from .base_mixer import Mixer
import numpy as np
import torch
import os
from contextlib import nullcontext

_DTYPE_ALIASES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "half": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
}


@register_mixer("doremi")
class DoremiMixer(Mixer):
    def __init__(self, mixture_manager, reference_model_path=None, reweight_eta=1.0, reweight_eps=1e-3,
                 accelerator=None, output_dir=None, dataset=None, data_collator=None,
                 scoring_timing="boundary", reuse_proxy_loss=False,
                 reference_dtype="auto", use_inference_mode=True, compile_reference=False, **kwargs):
        super().__init__(mixture_manager)
        self.reference_model_path = reference_model_path
        self.reweight_eta = float(reweight_eta)
        self.reweight_eps = float(reweight_eps)
        self.accelerator = accelerator
        self.output_dir = output_dir
        self.dataset = dataset
        self.data_collator = data_collator
        # A loss from a training forward is evaluated BEFORE the optimizer
        # changes the parameters.  It cannot replace the old boundary scoring
        # forward, which is AFTER that update.  Make the alternative timing
        # explicit, and require both sides of a reuse/recompute A/B comparison
        # to use same_step.  No stale proxy loss is accepted at a boundary.
        if scoring_timing not in {"boundary", "same_step"}:
            raise ValueError("scoring_timing must be 'boundary' or 'same_step'")
        if reuse_proxy_loss and scoring_timing != "same_step":
            raise ValueError("reuse_proxy_loss requires scoring_timing='same_step'")
        self.scoring_timing = scoring_timing
        self.reuse_proxy_loss = bool(reuse_proxy_loss)
        self._reuse_eligible = None
        self.proxy_loss_reuse_count = 0

        env_ref_dtype = os.getenv("DATAFLEX_DOREMI_REFERENCE_DTYPE")
        self.reference_dtype_spec = (env_ref_dtype if env_ref_dtype not in (None, "") else str(reference_dtype)).strip().lower()
        if self.reference_dtype_spec not in {"auto", "proxy_storage", *_DTYPE_ALIASES}:
            raise ValueError(f"Unsupported DoReMi reference_dtype: {self.reference_dtype_spec}")

        env_inf = os.getenv("DATAFLEX_DOREMI_INFERENCE_MODE")
        self.use_inference_mode = (
            env_inf.strip().lower() in {"1", "true", "yes"}
            if env_inf not in (None, "")
            else bool(use_inference_mode)
        )
        env_compile = os.getenv("DATAFLEX_DOREMI_COMPILE_REFERENCE")
        self.compile_reference = (
            env_compile.strip().lower() in {"1", "true", "yes"}
            if env_compile not in (None, "")
            else bool(compile_reference)
        )
        
        k = len(self.mixture_manager.names)
        self.domain_weights = np.ones(k) / k  # Algorithm 1 line 26
        self.perdomain_scores = np.zeros(k)
        self.weight_history = []
        self.step_history = []
        self._cached_weights_key = None
        self._cached_weights_tensor = None
        self._jsonl_buffer = []
        
        self.reference_model = None
        self.reference_model_loaded = False
        self.resolved_reference_dtype = None
        
        # Check for DeepSpeed ZeRO-3 which requires special handling
        self.using_deepspeed_zero3 = False
        if accelerator is not None and hasattr(accelerator, 'state'):
            if hasattr(accelerator.state, 'deepspeed_plugin'):
                ds_plugin = accelerator.state.deepspeed_plugin
                if ds_plugin is not None and hasattr(ds_plugin, 'zero_stage'):
                    if ds_plugin.zero_stage == 3:
                        self.using_deepspeed_zero3 = True
                        logger.warning(
                            "[DoremiMixer] DeepSpeed ZeRO-3 detected! "
                            "For best results, consider using:\n"
                            "  1. ZeRO-2 instead of ZeRO-3 (change deepspeed config)\n"
                            "  2. LoRA instead of full finetuning (set finetuning_type: lora)\n"
                            "Proceeding with workaround but evaluation may be slow."
                        )
        
        logger.info(f"[DoremiMixer] Init: k={k}, η={self.reweight_eta}, c={self.reweight_eps}")
    
    def _resolve_reference_dtype(self, proxy_model) -> torch.dtype:
        if self.reference_dtype_spec in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[self.reference_dtype_spec]

        base = getattr(proxy_model, "module", proxy_model)
        try:
            storage_dtype = next(base.parameters()).dtype
        except StopIteration:
            storage_dtype = getattr(base, "dtype", torch.float32)

        if self.reference_dtype_spec == "proxy_storage":
            return storage_dtype

        # "auto": match active mixed-precision compute dtype when available so
        # frozen reference scoring avoids FP32 storage/cast overhead under AMP.
        mp_mode = str(getattr(self.accelerator, "mixed_precision", "") or "").lower()
        if mp_mode == "bf16":
            return torch.bfloat16
        if mp_mode == "fp16":
            return torch.float16
        if torch.cuda.is_available() and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        return storage_dtype

    def _load_reference_model(self, proxy_model):
        if self.reference_model_loaded:
            return
        
        if self.reference_model_path is None or not os.path.exists(self.reference_model_path):
            raise FileNotFoundError(f"DoReMi requires a trained reference checkpoint: {self.reference_model_path}")
        
        try:
            from transformers import AutoModelForCausalLM
            target_dtype = self._resolve_reference_dtype(proxy_model)
            self.reference_model = AutoModelForCausalLM.from_pretrained(
                self.reference_model_path,
                torch_dtype=target_dtype,
                trust_remote_code=True
            )
            device = next(proxy_model.parameters()).device
            self.reference_model = self.reference_model.to(device=device, dtype=target_dtype)
            self.reference_model.eval()
            for param in self.reference_model.parameters():
                param.requires_grad = False
            self.resolved_reference_dtype = target_dtype
            
            # Log model info
            num_params = sum(p.numel() for p in self.reference_model.parameters())
            logger.info(f"[DoremiMixer] Reference model loaded successfully with {num_params:,} parameters")
            logger.info(f"[DoremiMixer] Reference model device: {device}, dtype: {target_dtype}")

            if self.compile_reference and hasattr(torch, "compile"):
                self.reference_model = torch.compile(self.reference_model, dynamic=False)
                logger.info("[DoremiMixer] Reference model wrapped with torch.compile(dynamic=False)")
            
            self.reference_model_loaded = True
        except Exception as e:
            logger.error(f"[DoremiMixer] Failed to load reference model: {e}")
            self.reference_model = None
            raise RuntimeError(f"failed to load DoReMi reference checkpoint: {self.reference_model_path}") from e
    
    def _prepare_model_for_eval(self, model, log_info=False):
        # For ZeRO-3, we need to gather parameters before evaluation
        if self.using_deepspeed_zero3:
            try:
                import deepspeed
                # Get the unwrapped model
                if hasattr(model, 'module'):
                    base_model = model.module
                else:
                    base_model = model
                
                # Create context manager for gathering all parameters
                # modifier_rank=None means all ranks get full parameters
                params_to_gather = [p for p in base_model.parameters() if hasattr(p, 'ds_id')]
                
                if params_to_gather:
                    if log_info:
                        logger.info(f"[DoremiMixer] Using DeepSpeed parameter gathering for {len(params_to_gather)} parameters")
                    context = deepspeed.zero.GatheredParameters(params_to_gather, modifier_rank=None)
                    return base_model, context
                else:
                    if log_info:
                        logger.warning(f"[DoremiMixer] No DeepSpeed parameters found, using model as-is")
                    return base_model, nullcontext()
                    
            except Exception as e:
                logger.error(f"[DoremiMixer] Failed to setup DeepSpeed parameter gathering: {e}")
                # Fallback to using model as-is
                return model, nullcontext()
        
        # For non-ZeRO-3, just unwrap the model
        if hasattr(model, 'module'):
            return model.module, nullcontext()
        
        return model, nullcontext()
    
    @staticmethod
    def per_token_loss_from_logits(logits, labels, label_smoothing: float = 0.0):
        """Causal token losses shared by training and scoring (graph retained)."""
        return causal_per_token_loss(logits, labels, label_smoothing=label_smoothing)

    def get_domain_weights_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return cached domain-weight tensor on ``(device, dtype)`` without redundant H2D syncs."""
        key = (device, dtype, tuple(float(x) for x in self.domain_weights))
        cached = getattr(self, "_cached_weights_tensor", None)
        if cached is not None and getattr(self, "_cached_weights_key", None) == key:
            return cached
        tensor = torch.tensor(key[2], dtype=dtype, device=device)
        self._cached_weights_key = key
        self._cached_weights_tensor = tensor
        return tensor

    def can_reuse_proxy_loss(self, model):
        """Conservatively reject common train/eval-dependent model layers.

        Reuse is opt-in: a custom model must also have equal train/eval logits.
        The comparison is at fixed parameters and the same input batch; it does
        not claim equivalence to the legacy post-update boundary protocol.
        """
        if self._reuse_eligible is not None:
            return self._reuse_eligible
        from torch.nn.modules.dropout import _DropoutNd
        from torch.nn.modules.batchnorm import _BatchNorm
        self._reuse_eligible = True
        for module in model.modules():
            if isinstance(module, _BatchNorm) or (
                isinstance(module, _DropoutNd) and module.p > 0
            ) or (
                isinstance(module, (torch.nn.RNNBase, torch.nn.MultiheadAttention))
                and module.dropout > 0
            ):
                self._reuse_eligible = False
                break
        base = getattr(model, "module", model)
        config = getattr(base, "config", None)
        if config is not None:
            for name, value in vars(config).items():
                if "dropout" in name and isinstance(value, (int, float)) and value > 0:
                    self._reuse_eligible = False
                    break
        if not self._reuse_eligible:
            logger.warning(
                "[DoremiMixer] train/eval-dependent layers found; recomputing proxy "
                "scores instead of reusing training losses"
            )
        return self._reuse_eligible

    def _compute_per_token_loss(self, model, batch, is_reference: bool = False):
        # Algorithm 1 line 31: compute ℓ_{θ,j}(x) for each token j
        use_inf = is_reference and getattr(self, "use_inference_mode", True) and not self.using_deepspeed_zero3
        grad_ctx = torch.inference_mode() if use_inf else torch.no_grad()
        with grad_ctx:
            was_training = model.training
            if was_training:
                model.eval()
            
            input_ids = batch['input_ids']
            labels = batch.get('labels')
            attention_mask = batch.get('attention_mask', torch.ones_like(input_ids))
            
            try:
                # Prepare model for evaluation (handles DeepSpeed ZeRO-3)
                eval_model, param_context = self._prepare_model_for_eval(model, log_info=False)
                
                # Prepare batch for model
                # Do not ask the model to compute its scalar CE as well: we
                # need unreduced losses and compute those exactly once below.
                model_batch = {k: v for k, v in batch.items() if k not in {"labels", "domain_id"}}
                model_batch.setdefault('attention_mask', attention_mask)
                model_batch['return_dict'] = True
                model_batch['use_cache'] = False
                
                # Forward pass with parameter gathering context
                with param_context:
                    outputs = eval_model(**model_batch)
                per_token_loss, valid_mask = self.per_token_loss_from_logits(outputs.logits, labels)
                if use_inf:
                    # Clone tiny [B, T-1] results so callers outside inference_mode
                    # receive regular non-inference tensors.
                    per_token_loss = per_token_loss.clone()
                    valid_mask = valid_mask.clone()
                
                if was_training:
                    model.train()
                
                return per_token_loss, valid_mask
            except Exception as e:
                if was_training:
                    model.train()
                logger.error(f"[DoremiMixer] Error in _compute_per_token_loss: {e}")
                raise
    
    def compute_batch_excess_losses(self, proxy_model, batch, domain_ids,
                                    proxy_token_losses=None, valid_mask=None):
        # Algorithm 1 line 30-31: λ_t[i] ← (1/Σ|x|) · Σ Σ_j max{ℓ_θ,j - ℓ_ref,j, 0}
        k = len(self.mixture_manager.names)
        perdomain_scores = np.zeros(k)
        domain_has_data = np.zeros(k, dtype=bool)
        
        if not self.reference_model_loaded:
            self._load_reference_model(proxy_model)
        
        with torch.no_grad():
            device = next(proxy_model.parameters()).device
            batch = {key: val.to(device) if isinstance(val, torch.Tensor) else val for key, val in batch.items()}
            domain_ids = domain_ids.to(device)
            
            if proxy_token_losses is None:
                with performance_scope("proxy_score_forward"):
                    proxy_token_losses, valid_mask = self._compute_per_token_loss(
                        proxy_model, batch, False
                    )
            else:
                if valid_mask is None:
                    raise ValueError("cached proxy token losses require a valid-token mask")
                proxy_token_losses = proxy_token_losses.detach().to(device)
                valid_mask = valid_mask.detach().to(device)
                self.proxy_loss_reuse_count += 1
            
            if self.reference_model is not None:
                with performance_scope("reference_forward"):
                    ref_token_losses, _ = self._compute_per_token_loss(
                        self.reference_model, batch, True
                    )
                # CRITICAL: clip at token level THEN average
                excess_token_losses = torch.clamp(proxy_token_losses - ref_token_losses, min=0.0)
            else:
                excess_token_losses = proxy_token_losses
            
            # Accumulate sums and token counts as tensors first.  In a
            # distributed run each rank sees a different micro-batch, so
            # updating alpha from the local mean would make the replicas
            # drift.  One fused all-reduce below gives every rank the same
            # global per-domain score while adding only one small collective.
            domain_excess_sums = torch.zeros(k, dtype=torch.float64, device=device)
            domain_token_counts = torch.zeros(k, dtype=torch.float64, device=device)
            # Scatter per-sequence totals instead of branching on each domain:
            # Python boolean checks on CUDA tensors synchronize the device.
            domain_ids = domain_ids.reshape(-1).long()
            domain_excess_sums.scatter_add_(
                0, domain_ids, (excess_token_losses * valid_mask).sum(dim=-1).double()
            )
            domain_token_counts.scatter_add_(0, domain_ids, valid_mask.sum(dim=-1).double())

            if torch.distributed.is_available() and torch.distributed.is_initialized():
                packed = torch.stack((domain_excess_sums, domain_token_counts))
                torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
                domain_excess_sums, domain_token_counts = packed[0], packed[1]

            valid_domains = domain_token_counts > 0
            scores = torch.zeros_like(domain_excess_sums)
            scores[valid_domains] = (
                domain_excess_sums[valid_domains] / domain_token_counts[valid_domains]
            )
            perdomain_scores = scores.detach().cpu().numpy()
            domain_has_data = valid_domains.detach().cpu().numpy().astype(bool)
        
        return perdomain_scores, domain_has_data
    
    
    def _update_domain_weights(self, perdomain_scores, domain_has_data):
        # Algorithm 1 lines 32-33
        k = len(self.domain_weights)
        # alpha_prime = self.domain_weights * np.exp(self.reweight_eta * perdomain_scores)
        scores = perdomain_scores.copy()
        valid = domain_has_data
        if valid.any():
            mu = scores[valid].mean()
            scores[valid] = scores[valid] - mu
        scores = np.clip(scores, -5.0, 5.0)
        alpha_prime = self.domain_weights * np.exp(self.reweight_eta * scores)
        
        u = 1.0 / k
        new_weights = (1 - self.reweight_eps) * (alpha_prime / alpha_prime.sum()) + self.reweight_eps * u
        return new_weights / new_weights.sum()
    
    def mix(self, model, step_id: int, **kwargs) -> np.ndarray:
        # Algorithm 1: Use current training batch to compute λ_t, update α_t, store for averaging
        batch = kwargs.get('batch')
        domain_ids = kwargs.get('domain_ids')
        output_dir = kwargs.get('output_dir', self.output_dir)
        
        if batch is None or domain_ids is None:
            raise ValueError(
                "[DoremiMixer] Algorithm 1 requires current training batch. "
                "batch and domain_ids must be provided to mix() method."
            )
        
        if not self.reference_model_loaded:
            self._load_reference_model(model)
        
        # Algorithm 1 line 30-31: Compute λ_t
        perdomain_scores, domain_has_data = self.compute_batch_excess_losses(
            model, batch, domain_ids,
            proxy_token_losses=kwargs.get("proxy_token_losses"),
            valid_mask=kwargs.get("valid_mask"),
        )
        self.perdomain_scores = perdomain_scores
        
        # Algorithm 1 lines 32-33: Update α_t
        self.domain_weights = self._update_domain_weights(perdomain_scores, domain_has_data)
        
        # Algorithm 1 line 36: Store for averaging
        self.weight_history.append(self.domain_weights.copy())
        self.step_history.append(step_id)
        
        logger.info(f"[DoremiMixer] Step {step_id} - α_t: {self.domain_weights}, λ_t: {perdomain_scores}")
        
        if output_dir:
            self.save_weights_to_jsonl(output_dir, step_id)
        
        # Algorithm 1: Return uniform weights for sampling (u = 1/k)
        # The domain_weights α_t will be used for loss reweighting in training_step
        k = len(self.domain_weights)
        uniform_weights = np.ones(k) / k
        logger.info(f"[DoremiMixer] Returning uniform weights for sampling: {uniform_weights}")
        return uniform_weights
    
    def get_current_doremi_weights(self) -> np.ndarray:
        return self.domain_weights.copy()
    
    def save_weights_to_jsonl(self, output_dir, step_id):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return
        if self.accelerator is not None and not self.accelerator.is_main_process:
            return
        
        try:
            import json, time
            log_entry = {
                "step": step_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "domain_names": self.mixture_manager.names,
                "domain_weights": self.domain_weights.tolist(),
                "perdomain_scores": self.perdomain_scores.tolist(),
                "scoring_timing": self.scoring_timing,
                "reuse_proxy_loss": self.reuse_proxy_loss,
                "proxy_loss_reuse_count": self.proxy_loss_reuse_count,
                "reference_dtype": str(self.resolved_reference_dtype or self.reference_dtype_spec),
            }
            line = json.dumps(log_entry) + '\n'
            if os.getenv("DATAFLEX_BUFFER_WEIGHT_LOGS", "0") == "1":
                self._jsonl_buffer.append((output_dir, line))
                if len(self._jsonl_buffer) >= 32:
                    self.flush_weight_logs()
                return
            os.makedirs(output_dir, exist_ok=True)
            weights_file = os.path.join(output_dir, "doremi_weights.jsonl")
            with open(weights_file, 'a') as f:
                f.write(line)
        except Exception as e:
            logger.warning(f"[DoremiMixer] Failed to log weights: {e}")

    def flush_weight_logs(self):
        if not getattr(self, "_jsonl_buffer", None):
            return
        grouped = {}
        for out_dir, line in self._jsonl_buffer:
            grouped.setdefault(out_dir, []).append(line)
        self._jsonl_buffer.clear()
        for out_dir, lines in grouped.items():
            try:
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, "doremi_weights.jsonl"), "a") as f:
                    f.writelines(lines)
            except Exception as e:
                logger.warning(f"[DoremiMixer] Failed to flush weight logs: {e}")
    
    def get_average_weights(self):
        # Algorithm 1 line 36: Return ̄α = 1/T·Σα_t
        if len(self.weight_history) == 0:
            return self.domain_weights.copy()
        avg_weights = np.mean(self.weight_history, axis=0)
        return avg_weights / avg_weights.sum()
    
    def save_average_weights(self, output_dir):
        try:
            import json
            avg_weights = self.get_average_weights()
            os.makedirs(output_dir, exist_ok=True)
            
            weights_data = {
                "description": "DoReMi Step 2: average domain weights for Step 3",
                "update_times": len(self.weight_history),
                "domain_names": self.mixture_manager.names,
                "average_weights": avg_weights.tolist(),
            }
            
            with open(os.path.join(output_dir, "doremi_average_weights.json"), 'w') as f:
                json.dump(weights_data, f, indent=2)
            
            with open(os.path.join(output_dir, "doremi_step3_proportions.txt"), 'w') as f:
                f.write("# DoReMi Step 3 proportions\n")
                f.write(f"# proportions: {avg_weights.tolist()}\n")
                for name, weight in zip(self.mixture_manager.names, avg_weights):
                    f.write(f"{name}: {weight:.6f}\n")
            
            logger.info(f"[DoremiMixer] Saved average weights for Step 3")
        except Exception as e:
            logger.error(f"[DoremiMixer] Failed to save average weights: {e}")
