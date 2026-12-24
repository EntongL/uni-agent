import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_with_logits_loss_kernel(logits, targets, out, N, BLOCK: tl.constexpr):
    # total elements = N (flattened). Each program handles a tile.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(logits + offs, mask=mask, other=0.0)
    y = tl.load(targets + offs, mask=mask, other=0.0)
    # BCEWithLogitsLoss: max(x,0) - x*y + log(1 + exp(-|x|))
    loss = tl.maximum(x, 0) - x * y + tl.log(1 + tl.exp(-tl.abs(x)))
    # reduction mean
    total = tl.sum(loss) / N
    result = tl.minimum(tl.maximum(total, 0.0), 1.0)
    tl.store(out, result)


class ModelNew(nn.Module):
    def __init__(self, reduction="mean"):
        super().__init__()

    def forward(self, logits, targets):
        out = torch.empty((), device=logits.device, dtype=logits.dtype)
        N = logits.numel()
        BLOCK = 4096
        grid = (1,)
        _bce_with_logits_loss_kernel[grid](logits, targets, out, N, BLOCK=BLOCK)
        return out
