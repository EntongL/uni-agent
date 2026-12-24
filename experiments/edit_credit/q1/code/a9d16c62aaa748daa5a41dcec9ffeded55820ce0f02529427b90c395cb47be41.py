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

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = A + rm[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rn[None, :]

    mask_m = rm < M
    mask_n = rn < N
    mask_k = rk < K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BK
        b_ptrs += BK * N

    # torch.fmod(x, 2) semantics: sign follows numerator x, magnitude |x| - 2*floor(|x|/2)
    x2 = acc * 2.0
    fmod2 = acc - tl.where(x2 >= 0, tl.floor(x2), tl.ceil(x2)) * 2.0

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, fmod2.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _cfg(M, N, K):
    BM = min(128, triton.next_power_of_2(max(M, 1)))
    BN = min(128, triton.next_power_of_2(max(N, 1)))
    BK = min(64, triton.next_power_of_2(max(K, 1)))
    return BM, BN, BK


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        X = x.contiguous()
        Y = y.contiguous()
        M, K = X.shape
        K2, N = Y.shape
        C = torch.empty((M, N), dtype=X.dtype, device=X.device)
        BM, BN, BK = _cfg(M, N, K)
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _mm_fmod_kernel[grid](
            X, Y, C,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return C
