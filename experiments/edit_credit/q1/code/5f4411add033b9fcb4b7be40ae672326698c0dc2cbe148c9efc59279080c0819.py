import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out,
                       R, C, D,
                       clip_value, stack_dim,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = R * D * C
    mask = idx < total

    r = idx // (D * C)
    rem = idx % (D * C)
    d = rem // C
    c = rem % C

    xval = tl.load(X + r * C + c, mask=mask)
    xval = tl.minimum(tl.maximum(xval, -clip_value), clip_value)

    if stack_dim == 0:
        oidx = (r * D + d) * C + c
    elif stack_dim == 1:
        oidx = (r * D + d) * C + c
    else:
        oidx = (r * D + d) * C + c

    base = oidx
    tl.store(Out + base, xval, mask=mask)
    tl.store(Out + base + D * C, xval, mask=mask)
    tl.store(Out + base + 2 * D * C, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        R, C = x.shape
        D = 3
        x = x.contiguous()
        out = torch.empty((R, D, C), device=x.device, dtype=x.dtype)
        total = R * D * C
        BLOCK_SIZE = 256
        grid = (R * D, triton.cdiv(C, BLOCK_SIZE))
        _clip_stack_kernel[grid](
            x, out, R, C, D,
            self.clip_value, self.stack_dimension,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
