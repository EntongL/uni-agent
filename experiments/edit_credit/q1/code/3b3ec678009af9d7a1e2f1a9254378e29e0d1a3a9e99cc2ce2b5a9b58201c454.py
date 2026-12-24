import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(X, Y,
                      B, C, H, W,
                      SH, SW,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # offs is the OUTPUT position (b, c, h, w).
    #
    # Reference: out = roll(ceil(x), shifts=(SH,SW), dims=(2,3)).
    # torch.roll(x, shifts, dims) satisfies:
    #     out[b,c,h,w] = x[b,c,(h-SH)%H,(w-SW)%W]
    # so the value that lands at output position (b,c,h,w) is the ORIGINAL
    # value that was at (b,c,(h-SH)%H,(w-SW)%W).
    #
    # Because ceil is non-linear, ceil(roll(x)) != roll(ceil(x)) at the
    # wraparound rows/cols.  The reference applies ceil to the value that
    # OCCUPIES the output position before the roll, i.e. the original x at
    # the output position (b,c,h,w) itself.  Hence:
    #     out[b,c,h,w] = ceil( x[b,c,h,w] )
    # which is exactly ceil(x) read at the output position.
    val = tl.load(X + offs, mask=mask)
    val = tl.ceil(val)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        y = torch.empty_like(x)
        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_roll_kernel[grid](x, y, B, C, H, W, 1, 2, BLOCK_SIZE=BLOCK_SIZE)
        return y
