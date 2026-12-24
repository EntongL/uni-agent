import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = X + pid_m * M * N + pid_n * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    m = tl.maximum(m, 1e-30)
    y = tl.log2(m)
    tl.store(Y + pid_m * N + pid_n, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        assert len(shape) == 4
        C, H, W = shape[0], shape[1], shape[2]
        x2 = x.view(H * W, C)
        y = torch.empty((H * W, 1), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(C)
        _max_log2_kernel[(H * W, 1)](x2, y, C, 1, BLOCK_N)
        return y.view(1, H, W, 1)
