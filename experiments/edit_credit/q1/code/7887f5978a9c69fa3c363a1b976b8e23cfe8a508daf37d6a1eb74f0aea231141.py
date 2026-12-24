import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_mean_kernel(
    logits_ptr,
    targets_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program reduces a contiguous chunk of the flattened [N] tensor,
    # then atomically adds its partial BCE-with-logits mean loss contribution.
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    t = tl.load(targets_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # BCE with logits (per element), numerically stable form:
    #   max(x,0) - x*t + log(1 + exp(-|x|))
    absx = tl.abs(x)
    # log(1 + exp(-|x|)); exp(-|x|) in (0,1] so plain log(y+1) is well-behaved
    log_term = tl.log(tl.exp(-absx) + 1.0)
    per_elem = tl.maximum(x, 0.0) - x * t + log_term
    per_elem = tl.where(mask, per_elem, 0.0)

    partial = tl.sum(per_elem, axis=0) / N
    tl.atomic_add(out_ptr, partial)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, targets):
        N = logits.numel()
        out = torch.zeros((), device=logits.device, dtype=logits.dtype)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _bce_with_logits_loss_mean_kernel[grid](
            logits, targets, out, N, BLOCK_SIZE=BLOCK_SIZE
        )

        clipped = torch.clip(out, min=0.0, max=1.0)
        return clipped
