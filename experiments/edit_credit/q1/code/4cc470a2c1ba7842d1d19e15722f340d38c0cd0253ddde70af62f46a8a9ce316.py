import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_inplace_kernel(x_ptr, C, H, W, s1, s2, BLOCK_SIZE: tl.constexpr):
    # In-place 2D toroidal roll + sin along dims (1,2); dim0 (N) untouched.
    # out[n, c, h, w] = sin( x[n, (c+s1) mod C, (h+s2) mod H, w] )
    # Each (n, c, h) row (width W) is an independent toroidal gather, so every
    # destination is written exactly once; the N dimension is a disjoint batch.
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    sc = (pid_c + s1) % C
    sh = (pid_h + s2) % H

    w = tl.arange(0, BLOCK_SIZE)
    mask = w < W

    src = x_ptr + ((pid_n * C + sc) * H + sh) * W + w
    dst = x_ptr + ((pid_n * C + pid_c) * H + pid_h) * W + w

    v = tl.load(src, mask=mask)
    tl.store(dst, tl.sin(v), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        N, C, H, W = x.shape
        grid = (C, H, N)
        _roll_sin_inplace_kernel[grid](
            x, C, H, W, s1, s2, BLOCK_SIZE=triton.next_power_of_2(W),
        )
        return x
