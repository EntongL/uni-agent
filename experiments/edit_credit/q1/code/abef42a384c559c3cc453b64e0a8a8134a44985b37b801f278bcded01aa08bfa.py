import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    A, B, C,
    M, N, K,
    sam, sak, sbk, sbn, scm, scn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + rm[:, None] * sam + rk[None, :] * sak
    b_ptrs = B + rk[:, None] * sbk + rn[None, :] * sbn

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk

    q = tl.floor(acc * 0.5)
    c = acc - q * 2.0
    c_ptrs = C + rm[:, None] * scm + rn[None, :] * scn
    tl.store(c_ptrs, c, mask=(mask_m[:, None] & mask_n[None, :]))


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        M, K = x.shape
        K2, N = y.shape
        assert K == K2

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = min(_next_pow2(M), 64)
        BN = min(_next_pow2(N), 128)
        BK = min(_next_pow2(K), 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_kernel[grid](
            x, y, out,
            M, N, K,
            x.stride(0), x.stride(1),
            y.stride(0), y.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN, BK=BK,
        )
        return out
