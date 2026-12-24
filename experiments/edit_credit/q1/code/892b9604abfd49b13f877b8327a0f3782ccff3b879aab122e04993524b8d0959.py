import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(v):
    # Abramowitz & Stegun 7.1.26 approximation for erf
    z = tl.abs(v)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496337) * t + 0.254829592)
    y = 1.0 - poly * t * tl.exp(-z * z)
    return tl.where(v < 0, -y, y)


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, B, D, K,
                    BK: tl.constexpr, BD: tl.constexpr):
    # x: (B, K, D) contiguous. out: (B, D) bool.
    # Computes erf(x) then torch.any along dim=1 (K), fused in one kernel.
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_k = tl.arange(0, BK)
    offs_d = pid_d * BD + tl.arange(0, BD)
    mask_d = offs_d < D
    acc = tl.zeros((BD,), dtype=tl.int32)
    base = x_ptr + pid_b * K * D
    for k0 in range(0, K, BK):
        kcur = k0 + offs_k
        mask_k = kcur < K
        mask2d = mask_k[:, None] & mask_d[None, :]
        xv = tl.load(base + kcur[:, None] * D + offs_d[None, :],
                     mask=mask2d, other=0.0)
        ev = _erf_approx(xv)
        nz = tl.sum((ev != 0.0).to(tl.int32), 0)
        acc += nz
    res = (acc > 0)
    tl.store(out_ptr + pid_b * D + offs_d, res, mask=mask_d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, K, D = x.shape[0], x.shape[1], x.shape[2]

        out = torch.empty((B, D), dtype=torch.bool, device=x.device)
        BD = 32
        BK = 32
        grid = (B, triton.cdiv(D, BD))
        _erf_any_kernel[grid](x, out, B, D, K, BK=BK, BD=BD)

        return out
