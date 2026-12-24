import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _fmod2(x):
    y = libdevice.fmodr32(x, 2.0)
    # fmodr32(x,2)=0 for finite inputs iff x==+/-inf (impossible for fp32 dot)
    # or x==+/-2^31 (odd integer exactly representable). Normalize sign to +.
    z = tl.where(y == 0.0, tl.where(x < 0.0, -y, y), y)
    return z


@triton.jit
def _mm_fmod_kernel(a_ptr, b_ptr, c_ptr,
                     M, N, K,
                     sam, sak, sbk, sbn, scm, scn,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b_ptrs = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn

    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            a = tl.load(a_ptrs, mask=(rk[None, :] < K - _k * BK), other=0.0)
            b = tl.load(b_ptrs, mask=(rk[:, None] < K - _k * BK), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk

    r = _fmod2(acc)

    c_ptrs = c_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptrs, r)


def _mm_fmod(x, y):
    M, K = x.shape
    K2, N = y.shape
    c = torch.empty((M, N), device=x.device, dtype=x.dtype)

    BM = 16
    BN = 64
    BK = 32

    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mm_fmod_kernel[grid](
        x, y, c,
        M, N, K,
        x.stride(0), x.stride(1),
        y.stride(0), y.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK,
        EVEN_K=(K % BK == 0),
    )
    return c


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _mm_fmod(x, y)
