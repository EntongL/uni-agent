import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(x_ptr, out_ptr, N, M,
                                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < N) & (offs_n[None, :] < M)
    ptr = x_ptr + offs_m[:, None] * M + offs_n[None, :]
    vals = tl.load(ptr, mask=mask)
    vals = tl.maximum(vals, 0.0)
    optr = out_ptr + (2 * offs_m[:, None]) * M + offs_n[None, :]
    omask = (2 * offs_m[:, None] < 2 * N) & (offs_n[None, :] < M)
    tl.store(optr, vals, mask=omask)
    tl.store(optr + M, vals, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        N, M = x.shape
        out = torch.empty((2 * N, M), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = triton.next_power_of_2(M)
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(M, BLOCK_N))
        _relu_repeat_interleave_kernel[grid](x, out, N, M,
                                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
