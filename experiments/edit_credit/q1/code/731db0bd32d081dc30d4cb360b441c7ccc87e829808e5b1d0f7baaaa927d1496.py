import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # Abramowitz & Stegun 7.1.26 approximation for erf
    z = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                 - 0.284496337) * t + 0.254829592) * t) * tl.exp(-z * z)
    res = tl.where(x < 0, -y, y)
    tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _any_kernel(erf_ptr, out_ptr, M, N,
                BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    tile = tl.load(erf_ptr + offs_m[:, None] * N + offs_n[None, :],
                   mask=mask2d, other=0.0)
    nz = (tile != 0.0).to(tl.int32)
    # reduce over axis 0 (the M / feature dim), result is [BN]
    anyv = tl.max(nz, 0)
    res = (anyv > 0)
    tl.store(out_ptr + offs_m * N + offs_n, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        M = x.shape[0]
        N = x.numel() // M
        x2 = x.reshape(M, N)
        total = M * N

        erf_out = torch.empty_like(x2)
        BLOCK_SIZE = 256
        grid1 = (triton.cdiv(total, BLOCK_SIZE),)
        _erf_kernel[grid1](x2, erf_out, total, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BM = 16
        BN = 16
        grid2 = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _any_kernel[grid2](erf_out, out, M, N, BM=BM, BN=BN)

        return out.reshape(orig_shape[0], *orig_shape[2:])


def get_inputs():
    x = torch.randn(16, 100, 50)
    return [x]


def get_init_inputs():
    return []
