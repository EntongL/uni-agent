import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(
    X,
    Y,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    base_x = X + pid * N + offs_n
    base_y0 = Y + (2 * pid) * N + offs_n
    base_y1 = Y + (2 * pid + 1) * N + offs_n
    mask = offs_n < N
    x = tl.load(base_x, mask=mask)
    xr = tl.maximum(x, 0.0)
    tl.store(base_y0, xr, mask=mask)
    tl.store(base_y1, xr, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty((2 * M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _relu_repeat_interleave_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        return y
