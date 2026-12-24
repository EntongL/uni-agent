import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(A, B, C, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    EVEN_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + (offs_m[:, None] * K) + offs_k[None, :]
    b_ptrs = B + (offs_k[:, None] * N) + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=C.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            k_rem = K - _k * BK
            a_mask = mask_m[:, None] & (offs_k[None, :] < k_rem)
            b_mask = (offs_k[:, None] < k_rem) & mask_n[None, :]
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    two = tl.full((), 2.0, dtype=acc.dtype)
    r = acc - two * tl.floor(acc / two)
    r = tl.where(acc >= 0, r, r + two)

    c_ptrs = C + (offs_m[:, None] * N) + offs_n[None, :]
    c_mask = (mask_m[:, None]) & (mask_n[None, :])
    tl.store(c_ptrs, r, mask=c_mask)


def _cfg(BM, BN, BK, ns, nw):
    return {"BM": BM, "BN": BN, "BK": BK, "num_warps": nw, "num_stages": ns}


def _pick_cfg(M, N, K):
    if M >= 32 and N >= 32:
        return _cfg(64, 64, 64, 3, 4)
    if M >= 16 and N >= 16:
        return _cfg(32, 32, 32, 3, 4)
    return _cfg(16, 16, 16, 2, 2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N = y.shape[1]
        BM, BN, BK, ns, nw = _pick_cfg(M, N, K)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_kernel[grid](x, y, out, M, N, K,
                              BM=BM, BN=BN, BK=BK, EVEN_K=(K % BK == 0),
                              num_warps=nw, num_stages=ns)
        return out
