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

    # offs is the OUTPUT linear position (b, c, h, w).
    #
    # Reference: out = roll(ceil(x), shifts=(SH,SW), dims=(2,3)).
    # torch.roll(x, shifts, dims) satisfies:
    #     out[b,c,h,w] = x[b,c,(h-SH)%H,(w-SW)%W]
    # Since ceil is elementwise,
    #     out[b,c,h,w] = ceil( x[b,c,(h-SH)%H,(w-SW)%W] )
    # i.e. read the SOURCE position (h-SH)%H, (w-SW)%W, ceil it, store at (h,w).
    #
    # Decompose the linear output index into (b, c, h, w).
    hw = W
    chw = H * W
    bchw = C * H * W
    b = offs // bchw
    rem_b = offs - b * bchw
    c = rem_b // chw
    rem_c = rem_b - c * chw
    h = rem_c // hw
    w = rem_c - h * hw

    # Source spatial coordinates (wrap-around).
    # Triton integer % follows C truncating semantics, so a negative dividend
    # yields a negative remainder.  Add the modulus first to force a
    # non-negative dividend, giving a true mathematical modulo in [0, H).
    sh = (h - SH + H) % H
    sw = (w - SW + W) % W

    # Rebuild the SOURCE linear index: b, c, sh, sw.
    src = ((b * C + c) * H + sh) * W + sw

    val = tl.load(X + src, mask=mask)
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
