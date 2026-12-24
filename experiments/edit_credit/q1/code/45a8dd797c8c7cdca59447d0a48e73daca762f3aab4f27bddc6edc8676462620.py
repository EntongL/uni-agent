import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_2d_kernel(x_ptr, out_ptr,
                        C, H, W,
                        s1, s2,
                        BLOCK_SIZE: tl.constexpr):
    # 2D grid over (c, h) as program_id scalars; single contiguous gather over
    # the row of width W.  c and h are per-program scalars (not data-dependent
    # index tensors), so no per-element gather index is ever built.
    c = tl.program_id(0)
    h = tl.program_id(1)
    src_c = (c - s1) % C
    src_h = (h - s2) % H

    w = tl.arange(0, BLOCK_SIZE)
    mask = w < W

    src = x_ptr + (src_c * H + src_h) * W + w
    dst = out_ptr + (c * H + h) * W + w
    val = tl.load(src, mask=mask)
    res = tl.sin(val)
    tl.store(dst, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        shape = x.shape
        assert len(shape) == 4, "expected a 4D input"
        N, C, H, W = shape
        out = torch.empty_like(x)
        BLOCK_SIZE = 512
        grid = (C, H, N)
        _roll_sin_2d_kernel[grid](
            x, out, C, H, W,
            int(s1), int(s2),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
