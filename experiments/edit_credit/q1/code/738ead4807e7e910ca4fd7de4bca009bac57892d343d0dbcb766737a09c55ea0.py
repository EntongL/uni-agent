import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, y_ptr, C, H, W, s1, s2, BLOCK_SIZE: tl.constexpr):
    # y[n, c, h, w] = x[n, (c+s1) mod C, (h+s2) mod H, w]
    # 2D toroidal gather along dims (1,2); dim0 (N) untouched.
    # x already holds sin of the input, so this gather is the roll operator.
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)

    sc = (pid_c + s1) % C
    sh = (pid_h + s2) % H

    w = tl.arange(0, BLOCK_SIZE)
    mask = w < W

    src = x_ptr + ((pid_n * C + sc) * H + sh) * W + w
    dst = y_ptr + ((pid_n * C + pid_c) * H + pid_h) * W + w

    tl.store(dst, tl.load(src, mask=mask), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        N, C, H, W = x.shape
        xs = torch.sin(x)
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(W)
        grid = (C, H, N)
        _roll_sin_kernel[grid](
            xs, out, C, H, W, s1, s2, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
