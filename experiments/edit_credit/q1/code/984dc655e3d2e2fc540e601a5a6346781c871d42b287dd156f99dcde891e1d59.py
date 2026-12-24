import torch
import triton
import triton.language as tl

_HAS_LIBDEV_ATAN2 = None
_HAS_ARCCOS = None


def _probe():
    global _HAS_LIBDEV_ATAN2, _HAS_ARCCOS
    try:
        tl.libdevice.atan2
        _HAS_LIBDEV_ATAN2 = True
    except Exception:
        _HAS_LIBDEV_ATAN2 = False
    try:
        tl.arccos
        _HAS_ARCCOS = True
    except Exception:
        _HAS_ARCCOS = False


@triton.jit
def _triu_polar_kernel(x_ptr, y_ptr, out_ptr, M, N,
                       HAS_LD: tl.constexpr, HAS_ARCC: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    rowmask = offs_m < M
    colmask = offs_n < N
    mask = rowmask[:, None] & colmask[None, :]
    keep = (offs_m[:, None] < offs_n[None, :]) & mask

    xv = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    xv = tl.where(keep, xv, 0.0)

    # r = sqrt(x^2 + y^2); theta = atan2(y, x);  out = exp(-r) * cos(theta)
    r = tl.sqrt(xv * xv + yv * yv)
    if HAS_LD:
        theta = tl.libdevice.atan2(yv, xv)
        out = tl.exp(-r) * tl.cos(theta)
    elif HAS_ARCC:
        theta = tl.arccos(xv / r)
        out = tl.exp(-r) * tl.cos(theta)
    else:
        theta = tl.sqrt(tl.maximum(0.0, 1.0 - (xv / r) * (xv / r)))
        out = tl.exp(-r) * tl.cos(theta)
    out = tl.where(mask, out, 0.0)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        _probe()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = min(64, triton.next_power_of_2(M))
        BN = min(64, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_polar_kernel[grid](x, y, out, M, N,
                                 HAS_LD=bool(_HAS_LIBDEV_ATAN2),
                                 HAS_ARCC=bool(_HAS_ARCCOS),
                                 BM=BM, BN=BN)
        return out
