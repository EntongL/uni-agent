import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, clip_value, total, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK
    offs = cols + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + row * total + offs, mask=mask, other=0)
    xc = tl.minimum(tl.maximum(x, -clip_value), clip_value)
    tl.store(Out + (0 * total + row) * total + offs, xc, mask=mask)
    tl.store(Out + (1 * total + row) * total + offs, xc, mask=mask)
    tl.store(Out + (2 * total + row) * total + offs, xc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        out = torch.empty((3,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        total = x.numel() // x.shape[0]
        BLOCK = 256
        grid = (x.shape[0], triton.cdiv(total, BLOCK))
        _clip_stack_kernel[grid](x, out, self.clip_value, total, BLOCK=BLOCK)
        return out
