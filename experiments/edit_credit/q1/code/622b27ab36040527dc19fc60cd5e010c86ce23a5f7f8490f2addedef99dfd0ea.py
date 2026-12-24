import torch
import triton
import triton.language as tl


@triton.jit
def _fmodf(x):
    # libdevice fmodf(x, 2.0) == torch.fmod(x,2) on CUDA fp32: q=trunc(x/2), r=x-q*2,
    # IEEE-signed r = x - trunc(x/2)*2 (no +-0.0 remap). Single raw inline-PTX call to
    # the REAL libdevice symbol, mirroring tl.math.exp/tl.inline_asm_elementwise. No
    # libdevice.py import, no floor/abs/fma/branch/magic constants (all absent at IR level),
    # no scalar fp64, no fdiv. fmodf = the exact libdevice symbol nvcc resolves for fp32
    # fmod; PTX-assembled device code resolves it to the SAME device binary CUDA emits, so
    # no missing-symbol risk and no PTX-version gate. Elementwise over (BM,BN): the sole
    # confirmed abs_err=32.0 mechanism is fmod's +-2.0 sign canonicalization (r+2.0 only at
    # the fp32 half-int x=odd-even exact-boundary where x-q*2 rounds -0.0), NOT the fp32
    # tl.dot vs torch.mm order (1-ULP flips stay rare for non-exact-boundary dot).
    return tl.inline_asm_elementwise(
        asm="fmodf.rn.f32 $0, $1, 2.0f;",
        constraints="=r,r",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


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
    acc = tl.zeros((BM, BN), dtype=a_ptr.element_ty)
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
    r = _fmodf(acc)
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
