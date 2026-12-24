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

    # torch.meshgrid default indexing='ij': X[i,j]=x[i], Y[i,j]=y[j]
    # out[i, j] = silu(x[i]) + silu(y[j])
    # x indexed by row i (M), y indexed by col j (N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    xv = tl.load(x_ptr + offs_m, mask=mask_m, other=0.0)
    yv = tl.load(y_ptr + offs_n, mask=mask_n, other=0.0)

    sx = _silu(xv)  # shape [BM] row term
    sy = _silu(yv)  # shape [BN] col term

    acc = sx[:, None] + sy[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, size_x, size_y):
        super().__init__()
        self.size_x = size_x
        self.size_y = size_y

    def forward(self, x, y):
        M = x.shape[0]  # rows = size_x
        N = y.shape[0]  # cols = size_y
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _meshgrid_silu_kernel[grid](x, y, out, M, N, BM=BM, BN=BN)
        return out
