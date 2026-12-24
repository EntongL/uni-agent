import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(
    X, Y, OUT,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    x_ptrs = X + rm[:, None] * K + rk[None, :]
    y_ptrs = Y + rk[:, None] * N + rn[None, :]

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        mask_k = rk < K
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(y_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_K
        y_ptrs += BLOCK_K * N
        rk += BLOCK_K

    # fmod(acc, 2) = acc - 2 * trunc(acc / 2)
    # trunc rounds toward zero, matching C fmod semantics
    q = (acc / 2.0).to(tl.int32).to(tl.float32)
    acc = acc - 2.0 * q

    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        K2, N = y.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _mm_fmod_kernel[grid](x, y, out, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
