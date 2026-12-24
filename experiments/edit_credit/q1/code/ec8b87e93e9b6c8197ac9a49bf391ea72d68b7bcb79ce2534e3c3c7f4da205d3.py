import torch
import triton
import triton.language as tl


@triton.jit
def _fmod2_fp32(x):
    # C/PyTorch fmod(x,2.0): q=trunc(x*0.5) toward zero, q*2 exact, r=x-q*2 in (-2,2),
    # sign follows dividend. trunc(z)=floor(z)-floor(z-1), floor-only (no libdevice,
    # no scalar fp64, no fma, no magic constants).
    z = x * 0.5
    q = tl.floor(z) - tl.floor(z - 1.0)
    r = x - q * 2.0
    return r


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
    r = _fmod2_fp32(acc)
    c_ptrs = c_ptr + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptrs, r)


def _mm_fmod(x, y):
    M, K = x.shape
    N = y.shape[1]
    c = torch.empty((M, N), device=x.device, dtype=torch.float32)
    BM, BN, BK = 16, 64, 32
    _mm_fmod_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        x, y, c, M, N, K,
        x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK, EVEN_K=(K % BK == 0),
    )
    return c


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _mm_fmod(x, y)
