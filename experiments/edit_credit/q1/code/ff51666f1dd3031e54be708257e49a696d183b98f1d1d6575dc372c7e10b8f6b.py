import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    A, B, C,
    M, N, K,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + (offs_m[:, None] * K) + offs_k[None, :]
    b_ptrs = B + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=C.dtype.element_ty)
    for _ in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K * N

    # C-style fmod: sign of dividend (x), magnitude remainder. acc float32, 2.0 positive.
    mag = tl.abs(acc)
    n = tl.floor(mag / 2.0)
    rem = mag - n * 2.0
    res = tl.where(acc < 0, -rem, rem)

    c_ptrs = C + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(c_ptrs, res)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        K2, N = y.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_SIZE_M = min(_next_pow2(M), 64)
        BLOCK_SIZE_N = min(_next_pow2(N), 64)
        BLOCK_SIZE_K = min(_next_pow2(K), 64)

        grid = (M // BLOCK_SIZE_M, N // BLOCK_SIZE_N)
        _mm_fmod_kernel[grid](
            x, y, out,
            M, N, K,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )
        return out
