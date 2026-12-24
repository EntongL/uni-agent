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
def _any_kernel(x_ptr, out_ptr, B, D, K,
                BK: tl.constexpr, BD: tl.constexpr):
    # x: (B, K, D) contiguous. out: (B, D).
    # Each program handles one (b, d_block) tile and loops over K.
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_d = pid_d * BD + tl.arange(0, BD)
    mask_d = offs_d < D
    acc = tl.zeros((BD,), dtype=tl.int32)
    for k0 in range(0, K, BK):
        kcur = k0 + offs_k
        mask_k = kcur < K
        mask2d = mask_k[:, None] & mask_d[None, :]
        base = x_ptr + pid_b * K * D
        tile = tl.load(base + kcur[:, None] * D + offs_d[None, :],
                       mask=mask2d, other=0.0)
        nz = tl.sum((tile != 0.0).to(tl.int32), 0)
        acc += nz
    res = (acc > 0)
    tl.store(out_ptr + pid_b * D + offs_d, res, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        B = shape[0]
        K = shape[1]
        D = shape[2]
        total = x.numel()

        erf_out = torch.empty_like(x)
        BLOCK_SIZE = 256
        grid1 = (triton.cdiv(total, BLOCK_SIZE),)
        _erf_kernel[grid1](x, erf_out, total, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((B, D), dtype=torch.bool, device=x.device)
        BD = 32
        BK = 32
        grid2 = (B, triton.cdiv(D, BD))
        _any_kernel[grid2](erf_out, out, B, D, K, BK=BK, BD=BD)

        return out


def get_inputs():
    x = torch.randn(16, 100, 50)
    return [x]


def get_init_inputs():
    return []
