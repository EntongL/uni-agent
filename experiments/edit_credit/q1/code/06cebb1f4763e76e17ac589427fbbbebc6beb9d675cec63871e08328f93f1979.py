import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    A, B, C,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    mask_a = mask_m[:, None] & mask_k[None, :]
    mask_b = mask_k[:, None] & mask_n[None, :]

    acc = tl.zeros((BM, BN), dtype=A.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    # fmod(acc, 2.0) with C semantics: acc - 2 * trunc(acc / 2)
    q = acc * 0.5
    q = tl.where(q >= 0, tl.floor(q), tl.ceil(q))
    acc = acc - 2.0 * q

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    mask_c = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_c)


def _cfg(M, N, K):
    BM = 16 if M <= 16 else 32 if M <= 32 else 64 if M <= 64 else 128
    BM = 16 if BM > M else BM
    BN = 64
    BK = 32 if K <= 64 else 64
    return BM, BN, BK


def _launch(x, y):
    M, K = x.shape
    K2, N = y.shape
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK = _cfg(M, N, K)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mm_fmod_kernel[grid](
        x, y, out,
        M, N, K,
        BM=BM, BN=BN, BK=BK,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _launch(x, y)
