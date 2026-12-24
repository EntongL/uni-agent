import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu(v):
    return v * tl.sigmoid(v)


@triton.jit
def _meshgrid_silu_kernel(x_ptr, y_ptr, out_ptr,
                          M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # out[i, j] = silu(x[j]) + silu(y[i])
    # x is indexed by column j, y is indexed by row i
    yv = tl.load(y_ptr + offs_m)
    xv = tl.load(x_ptr + offs_n)

    sy = _silu(yv)  # shape [BM]
    sx = _silu(xv)  # shape [BN]

    # broadcast: row term + col term
    acc = sy[:, None] + sx[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        M = x.shape[0]  # rows = size_x
        N = y.shape[0]  # cols = size_y
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _meshgrid_silu_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
