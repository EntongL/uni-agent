import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_mean_kernel(logits, targets, out, N, BLOCK: tl.constexpr):
    # logits and targets are 2D: [rows, cols], total N elements
    # Compute BCEWithLogitsLoss with reduction='mean', then clip to [0, 1]
    # BCEWithLogitsLoss: max(x,0) - x*z + log(1+exp(-|x|))
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(logits + offs, mask=mask, other=0.0)
    z = tl.load(targets + offs, mask=mask, other=0.0)
    # numerically stable BCE with logits
    loss = tl.maximum(x, 0) - x * z + tl.log(1 + tl.exp(-tl.abs(x)))
    total = tl.sum(loss, axis=0)
    mean_loss = total / N
    clipped = tl.minimum(tl.maximum(mean_loss, 0.0), 1.0)
    tl.store(out, clipped)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

    def forward(self, logits, targets):
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        N = logits.numel()
        BLOCK = 4096
        grid = (1,)
        _bce_with_logits_loss_mean_kernel[grid](
            logits, targets, out, N, BLOCK=BLOCK
        )
        return out
