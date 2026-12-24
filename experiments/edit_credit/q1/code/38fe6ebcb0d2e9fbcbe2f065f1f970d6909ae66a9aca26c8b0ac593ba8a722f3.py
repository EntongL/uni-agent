import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bce_sqrt_kernel(logits_ptr, targets_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    logits = tl.load(logits_ptr + offs, mask=mask)
    targets = tl.load(targets_ptr + offs, mask=mask)
    # BCEWithLogitsLoss: max(x,0) - x*z + log(1+exp(-|x|))
    x = logits
    z = targets
    loss = tl.maximum(x, 0.0) - x * z + tl.log(1.0 + tl.exp(-tl.abs(x)))
    result = tl.sqrt(loss)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):
        out = torch.empty_like(logits)
        numel = logits.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _bce_sqrt_kernel[grid](logits, targets, out, numel, BLOCK=BLOCK)
        return out
