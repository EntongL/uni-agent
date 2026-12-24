import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, y_ptr, C, H, W, s1, s2, BLOCK_SIZE: tl.constexpr):
    # out[n, c, h, w] = sin(x[n, (c+s1) mod C, (h+s2) mod H, w])
    # dims=(1,2) shift, dim0 (N) untouched. Each (n, c, h) row is contiguous over W.
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    # toroidal source indices
    sc = (pid_c + s1) % C
    sh = (pid_h + s2) % H

    w = tl.arange(0, BLOCK_SIZE)
    mask = w < W

    src = x_ptr + ((pid_n * C + sc) * H + sh) * W + w
    dst = y_ptr + ((pid_n * C + pid_c) * H + pid_h) * W + w

    val = tl.load(src, mask=mask)
    tl.store(dst, tl.sin(val), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (C, H, N)
        _roll_sin_kernel[grid](
            x, out, C, H, W, s1, s2, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
