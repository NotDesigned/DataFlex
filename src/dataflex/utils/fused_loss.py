"""Memory-efficient causal token cross-entropy with Triton online-softmax fusion.

Avoids materializing full ``[B, T - 1, V]`` FP32 logit and gradient buffers on
large-vocabulary language models (e.g., Qwen2.5 ``V = 151,936``), while
preserving exact FP32 online log-sum-exp numerics and ``ignore_index`` masking.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    @triton.jit
    def _causal_ce_fwd_kernel(
        logits_ptr,
        labels_ptr,
        losses_ptr,
        lse_ptr,
        T_shift,
        V,
        stride_lb,
        stride_lt,
        smoothing,
        ignore_index,
        STORE_LSE: tl.constexpr,
        HAS_SMOOTHING: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        t_shift_i64 = T_shift.to(tl.int64)
        b = row_idx // t_shift_i64
        t = row_idx % t_shift_i64

        y = tl.load(labels_ptr + row_idx).to(tl.int64)
        if y == ignore_index:
            tl.store(losses_ptr + row_idx, 0.0)
            if STORE_LSE:
                tl.store(lse_ptr + row_idx, 0.0)
            return

        row_ptr = logits_ptr + b * stride_lb.to(tl.int64) + t * stride_lt.to(tl.int64)
        m = -float("inf")
        d = 0.0
        s = 0.0

        for v_start in range(0, V, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(x, axis=0)
            m_new = tl.maximum(m, block_max)
            d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new
            if HAS_SMOOTHING:
                s += tl.sum(tl.where(mask, x, 0.0), axis=0)

        lse = m + tl.log(d)
        x_y = tl.load(row_ptr + y).to(tl.float32)
        if HAS_SMOOTHING:
            loss = (1.0 - smoothing) * (lse - x_y) + smoothing * (lse - s / V)
        else:
            loss = lse - x_y

        tl.store(losses_ptr + row_idx, loss)
        if STORE_LSE:
            tl.store(lse_ptr + row_idx, lse)

    @triton.jit
    def _causal_ce_bwd_kernel(
        logits_ptr,
        labels_ptr,
        lse_ptr,
        grad_loss_ptr,
        grad_logits_ptr,
        T_shift,
        V,
        stride_lb,
        stride_lt,
        stride_glb,
        stride_glt,
        smoothing,
        ignore_index,
        HAS_SMOOTHING: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row_idx = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        t_shift_i64 = T_shift.to(tl.int64)
        b = row_idx // t_shift_i64
        t = row_idx % t_shift_i64

        cols = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < V
        out_ptr = grad_logits_ptr + b * stride_glb.to(tl.int64) + t * stride_glt.to(tl.int64) + cols

        y = tl.load(labels_ptr + row_idx).to(tl.int64)
        if y == ignore_index:
            tl.store(out_ptr, tl.zeros([BLOCK_V], dtype=grad_logits_ptr.dtype.element_ty), mask=mask)
            return

        g = tl.load(grad_loss_ptr + row_idx).to(tl.float32)
        lse = tl.load(lse_ptr + row_idx).to(tl.float32)
        in_ptr = logits_ptr + b * stride_lb.to(tl.int64) + t * stride_lt.to(tl.int64) + cols
        x = tl.load(in_ptr, mask=mask, other=-float("inf")).to(tl.float32)

        prob = tl.exp(x - lse)
        if HAS_SMOOTHING:
            target = tl.where(cols == y, 1.0 - smoothing, 0.0) + smoothing / V
        else:
            target = tl.where(cols == y, 1.0, 0.0)
        dx = g * (prob - target)
        tl.store(out_ptr, dx.to(grad_logits_ptr.dtype.element_ty), mask=mask)


def _select_block_v(vocab_size: int) -> tuple[int, int]:
    block_v = min(4096, max(64, triton.next_power_of_2(vocab_size)))
    num_warps = 8 if block_v >= 2048 else (4 if block_v >= 512 else 2)
    return block_v, num_warps


class _TritonCausalCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, shift_labels: torch.Tensor, ignore_index: int, label_smoothing: float):
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        batch_size, seq_len, vocab_size = logits.shape
        t_shift = seq_len - 1
        n_rows = batch_size * t_shift

        losses = torch.empty((batch_size, t_shift), dtype=torch.float32, device=logits.device)
        needs_grad = bool(ctx.needs_input_grad[0])
        lse = torch.empty((batch_size, t_shift), dtype=torch.float32, device=logits.device) if needs_grad else losses

        if n_rows > 0:
            block_v, num_warps = _select_block_v(vocab_size)
            _causal_ce_fwd_kernel[(n_rows,)](
                logits,
                shift_labels,
                losses,
                lse,
                t_shift,
                vocab_size,
                logits.stride(0),
                logits.stride(1),
                float(label_smoothing),
                int(ignore_index),
                STORE_LSE=needs_grad,
                HAS_SMOOTHING=label_smoothing > 0.0,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )

        if needs_grad:
            ctx.save_for_backward(logits, shift_labels, lse)
            ctx.ignore_index = int(ignore_index)
            ctx.label_smoothing = float(label_smoothing)
        return losses

    @staticmethod
    def backward(ctx, grad_losses: torch.Tensor):
        logits, shift_labels, lse = ctx.saved_tensors
        batch_size, seq_len, vocab_size = logits.shape
        t_shift = seq_len - 1
        n_rows = batch_size * t_shift

        grad_losses_c = grad_losses.contiguous()
        grad_logits = torch.empty_like(logits)
        grad_logits[:, -1, :].zero_()

        if n_rows > 0:
            block_v, num_warps = _select_block_v(vocab_size)
            grid = (n_rows, triton.cdiv(vocab_size, block_v))
            _causal_ce_bwd_kernel[grid](
                logits,
                shift_labels,
                lse,
                grad_losses_c,
                grad_logits,
                t_shift,
                vocab_size,
                logits.stride(0),
                logits.stride(1),
                grad_logits.stride(0),
                grad_logits.stride(1),
                ctx.label_smoothing,
                ctx.ignore_index,
                HAS_SMOOTHING=ctx.label_smoothing > 0.0,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
        return grad_logits, None, None, None


def _chunked_causal_ce(
    logits: torch.Tensor,
    shift_labels: torch.Tensor,
    *,
    ignore_index: int,
    label_smoothing: float,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Bounded-memory fallback when Triton is disabled or running on CPU."""
    batch_size, seq_len, vocab_size = logits.shape
    t_shift = seq_len - 1
    if t_shift <= 0 or batch_size == 0:
        return logits.new_zeros((batch_size, max(0, t_shift)), dtype=torch.float32)

    flat_labels = shift_labels.reshape(-1)
    pieces = []
    # Slice along sequence before flattening so non-contiguous [:, :-1, :] only
    # materializes one small token chunk in FP32 at a time.
    for t_start in range(0, t_shift, chunk_tokens):
        t_end = min(t_shift, t_start + chunk_tokens)
        sub_logits = logits[:, t_start:t_end, :].reshape(-1, vocab_size).float()
        sub_labels = shift_labels[:, t_start:t_end].reshape(-1)
        sub_loss = F.cross_entropy(
            sub_logits,
            sub_labels,
            reduction="none",
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        ).view(batch_size, t_end - t_start)
        pieces.append(sub_loss)
    del flat_labels
    return torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]


def causal_per_token_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted causal LM per-token FP32 losses and valid target mask.

    Modes via ``DATAFLEX_FUSED_CE``:
      - ``auto`` / ``1`` / ``triton`` (default): Triton online-softmax kernel on
        CUDA 3D tensors; chunked or eager fallback on CPU / small tensors.
      - ``chunked``: bounded-memory token-chunked ``F.cross_entropy``.
      - ``0`` / ``eager``: stock full-tensor ``F.cross_entropy``.
    """
    shift_labels = labels[..., 1:].contiguous().long()
    valid_mask = shift_labels != ignore_index
    mode = os.getenv("DATAFLEX_FUSED_CE", "auto").strip().lower()

    if (
        mode in {"auto", "1", "true", "triton"}
        and _TRITON_AVAILABLE
        and logits.is_cuda
        and logits.ndim == 3
        and logits.size(1) > 1
        and logits.size(2) >= 64
    ):
        losses = _TritonCausalCrossEntropy.apply(
            logits, shift_labels, int(ignore_index), float(label_smoothing)
        )
        return losses, valid_mask

    if mode == "chunked" or (
        mode in {"auto", "1", "true"}
        and logits.ndim == 3
        and logits.numel() >= 4_000_000
    ):
        losses = _chunked_causal_ce(
            logits,
            shift_labels,
            ignore_index=ignore_index,
            label_smoothing=float(label_smoothing),
        )
        return losses, valid_mask

    shift_logits = logits[..., :-1, :]
    if not shift_logits.is_contiguous():
        shift_logits = shift_logits.contiguous()
    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=ignore_index,
        label_smoothing=float(label_smoothing),
    ).view(shift_labels.size())
    return losses, valid_mask
