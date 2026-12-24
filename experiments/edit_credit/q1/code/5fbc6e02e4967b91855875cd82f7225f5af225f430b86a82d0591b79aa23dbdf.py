import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_loop_kernel(x_ptr, out_ptr,
                          C, H, W,
                          s1, s2,
                          BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs.  Each program loops over the (c, h) plane
    # coordinates as scalar loop indices (never data-dependent) and performs a
    # single contiguous gather over the row of width W.  This avoids building a
    # per-element (data-dependent) gather index, which is unreliable on this
    # Triton/Ascend backend, while keeping the whole operator in Triton.
    nprog = tl.num_programs(0)
    stride = C * H

    for base in tl.range(0, stride, nprog):
        for j in tl.range(0, H):
            c = base + j
            h = (j - s2) % H
            src_c = (c - s1) % C
            dst_row = x_ptr + (c * H + h) * W
            src_row = x_ptr + (src_c * H + h) * W
            for k0 in tl.range(0, W, BLOCK_SIZE):
                w = k0 + tl.arange(0, BLOCK_SIZE)
                mask = w < W
                val = tl.load(src_row + w, mask=mask)
                res = tl.sin(val)
                tl.store(dst_row + w, res, mask=mask)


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
        BLOCK_SIZE = 256
        grid = (256,)
        _roll_sin_loop_kernel[grid](
            x, out, C, H, W,
            int(s1), int(s2),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
