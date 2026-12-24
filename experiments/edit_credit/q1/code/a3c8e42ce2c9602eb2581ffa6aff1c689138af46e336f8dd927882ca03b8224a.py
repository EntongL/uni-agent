import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_silu_kernel(x_ptr, y_ptr, out_ptr, M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    y = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    # silu(z) = z * sigmoid(z) = z / (1 + exp(-z))
    x_silu = x / (1.0 + tl.exp(-x))
    y_silu = y / (1.0 + tl.exp(-y))

    val = x_silu[:, None] + y_silu[None, :]

    offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M = x.shape[0]
        N = y.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _meshgrid_silu_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
