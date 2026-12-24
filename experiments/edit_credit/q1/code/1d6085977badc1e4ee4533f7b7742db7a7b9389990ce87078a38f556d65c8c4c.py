import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_mean_clip_kernel(
    logits_ptr,
    targets_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program reduces a contiguous chunk of the flattened [N] tensor,
    # then atomically adds its partial BCE-with-logits mean loss contribution.
    # The clip (min 0.0, max 1.0) is applied to the final reduced mean here so
    # the entire operator computation stays inside the Triton kernel.
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(logits_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    t = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # BCE with logits (per element), numerically stable form:
    #   max(x,0) - x*t + log(1 + exp(-|x|))
    absx = tl.abs(x)
    log_term = tl.log(tl.exp(-absx) + 1.0)
    per_elem = tl.maximum(x, 0.0) - x * t + log_term
    per_elem = tl.where(mask, per_elem, 0.0)

    partial = tl.sum(per_elem, axis=0) / N
    tl.atomic_add(out_ptr, partial)

    # Final program (program 0) applies the clip to the fully reduced mean.
    if tl.program_id(0) == 0:
        final = tl.load(out_ptr)
        final = tl.minimum(tl.maximum(final, 0.0), 1.0)
        tl.store(out_ptr, final)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        N = logits.numel()
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        out.fill_(0.0)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _bce_with_logits_loss_mean_clip_kernel[grid](
            logits, targets, out, N, BLOCK_SIZE=BLOCK_SIZE
        )

        return out
