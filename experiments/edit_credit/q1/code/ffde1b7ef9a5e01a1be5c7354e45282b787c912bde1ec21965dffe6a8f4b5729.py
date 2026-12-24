import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_add_kernel(x_ptr, detach_ptr, tril_ptr, out_ptr, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      NUM_N: tl.constexpr):
    pid = tl.program_id(0)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    # keep only main diagonal and below
    x = tl.where(offs_m[:, None] >= offs_n[None, :], x, 0.0)
    d = tl.load(detach_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    t = tl.load(tril_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    result = x + d + t
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, detach_shape, tril_shape):
        super().__init__()
        self.detach = nn.Parameter(torch.randn(detach_shape))
        self.tril = nn.Parameter(torch.randn(tril_shape))
        self._out = torch.empty(tuple(detach_shape), dtype=torch.float32)

    def forward(self, x):
        x = torch.detach(x)
        out = self._out
        M, N = x.shape
        BLOCK_M = 32
        BLOCK_N = 32
        num_m = (M + BLOCK_M - 1) // BLOCK_M
        num_n = (N + BLOCK_N - 1) // BLOCK_N
        grid = (num_m * num_n,)
        _tril_add_kernel[grid](x, self.detach, self.tril, out, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                               NUM_N=num_n)
        return out
