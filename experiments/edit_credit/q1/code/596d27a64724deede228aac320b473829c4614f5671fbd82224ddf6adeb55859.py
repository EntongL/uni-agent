import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_transpose_kernel(x_ptr, out_ptr, M, N,
                            BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    # load x[m, n]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    y = tl.log(1.0 + x)
    # store transposed: out[n, m] = y[m, n]
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :],
             tl.trans(y),
             mask=mask_n[:, None] & mask_m[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _log1p_transpose_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
