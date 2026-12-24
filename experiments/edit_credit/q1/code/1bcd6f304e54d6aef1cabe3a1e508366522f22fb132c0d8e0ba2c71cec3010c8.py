import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_relu_kernel(X, Y, R, N, RPT, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    x_idx = pid_m // RPT
    n_base = pid_n * BLOCK_SIZE
    offs_n = n_base + tl.arange(0, BLOCK_SIZE)
    mask_n = offs_n < N

    x_ptrs = X + x_idx * N + offs_n
    vals = tl.load(x_ptrs, mask=mask_n, other=0.0)
    vals = tl.maximum(vals, 0.0)
    y_ptrs = Y + pid_m * N + offs_n
    tl.store(y_ptrs, vals, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        M, N = x.shape
        RPT = self.repeat_times
        R = M * RPT
        out = torch.empty((R, N), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 128
        BN = triton.next_power_of_2(N)
        if BN < BLOCK_SIZE:
            BN = BLOCK_SIZE

        grid = (R, N // BN)
        _repeat_interleave_relu_kernel[grid](x, out, R, N, RPT, BLOCK_SIZE=BN)
        return out
