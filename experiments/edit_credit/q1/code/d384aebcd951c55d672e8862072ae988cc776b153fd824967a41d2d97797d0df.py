import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(X, Y, OUT,
                    M, N, K,
                    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=X.dtype.element_ty)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    y_ptrs = Y + offs_k[:, None] * N + offs_n[None, :]

    for _k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        mask_k = offs_k < K
        x_mask = mask_m[:, None] & mask_k[None, :]
        y_mask = mask_k[:, None] & mask_n[None, :]
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        y = tl.load(y_ptrs, mask=y_mask, other=0.0)
        acc += tl.dot(x, y)
        x_ptrs += BLOCK_SIZE_K
        y_ptrs += BLOCK_SIZE_K * N

    two = tl.full((), 2.0, dtype=acc.dtype)
    half = tl.full((), 0.5, dtype=acc.dtype)
    # torch.fmod(a, 2) = a - 2 * trunc(a / 2); trunc(x) = copysign(floor(|x|), x)
    ax = tl.abs(acc)
    fx = tl.floor(ax * half)
    trunc = tl.where(acc >= 0, fx, -fx)
    out = acc - two * trunc

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, out, mask=out_mask)


def _next_pow2(v):
    n = 1
    while n < v:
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

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _mm_fmod_kernel[grid](x, y, out, M, N, K,
                              BLOCK_SIZE_M=BLOCK_SIZE_M,
                              BLOCK_SIZE_N=BLOCK_SIZE_N,
                              BLOCK_SIZE_K=BLOCK_SIZE_K)
        return out
