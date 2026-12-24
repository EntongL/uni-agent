import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_add_kernel(x_ptr, detach_ptr, tril_ptr, out_ptr, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask, other=0.0)
    # keep only main diagonal and below
    x = tl.where(offs_m[:, None] >= offs_n[None, :], x, 0.0)
    d = tl.load(detach_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask, other=0.0)
    t = tl.load(tril_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask, other=0.0)
    out = x + d + t
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, detach_shape, tril_shape):
        super().__init__()
        self.detach = nn.Parameter(torch.randn(detach_shape))
        self.tril = nn.Parameter(torch.randn(tril_shape))
        self._M = detach_shape[0]
        self._N = detach_shape[1]
        self._out = torch.empty(detach_shape)

    def forward(self, x):
        M, N = self._M, self._N
        BLOCK_M = 32
        BLOCK_N = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
        _tril_add_kernel[grid](x, self.detach, self.tril, self._out, M, N,
                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return self._out
