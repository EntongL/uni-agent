import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_clip_kernel(logits_ptr, targets_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    logits = tl.load(logits_ptr + offs, mask=mask, other=0.0)
    targets = tl.load(targets_ptr + offs, mask=mask, other=0.0)
    # BCEWithLogitsLoss: max(x,0) - x*z + log(1 + exp(-|x|))
    loss = tl.maximum(logits, 0.0) - logits * targets + tl.log(1.0 + tl.exp(-tl.abs(logits)))
    loss = tl.minimum(tl.maximum(loss, 0.0), 1.0)
    total = tl.sum(loss)
    mean = total / N
    tl.store(out_ptr, mean)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

    def forward(self, logits, targets):
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        N = logits.numel()
        BLOCK = triton.next_power_of_2(N)
        _bce_clip_kernel[(1,)](logits, targets, out, N, BLOCK=BLOCK)
        return out
