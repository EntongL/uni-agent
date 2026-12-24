import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    X, Y, Out,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        a_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = Y + offs_k[:, None] * N + offs_n[None, :]

        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)

        acc += tl.dot(a, b)

    # torch.fmod(x, 2) = x - trunc(x / 2) * 2  (truncation toward zero)
    half = acc / 2.0
    sign = tl.where(half >= 0, 1.0, -1.0)
    q = sign * tl.floor(tl.abs(half))
    result = acc - q * 2.0

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None] & mask_n[None, :])


def _mm_fmod(x, y):
    M, K = x.shape
    K2, N = y.shape
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)

    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_K = 16

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _mm_fmod_kernel[grid](
        x, y, out,
        M, N, K,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _mm_fmod(x, y)
