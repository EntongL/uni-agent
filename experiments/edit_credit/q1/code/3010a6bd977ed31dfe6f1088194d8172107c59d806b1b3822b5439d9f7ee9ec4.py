import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(A, B, C, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    rm_mask = rm < M
    rn_mask = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=C.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        rk_mask = rk < K
        a_ptrs = A + rm[:, None] * K + rk[None, :]
        b_ptrs = B + rk[:, None] * N + rn[None, :]
        a_mask = rm_mask[:, None] & rk_mask[None, :]
        b_mask = rk_mask[:, None] & rn_mask[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)

    acc = tl.fmod(acc, 2.0)

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    c_mask = rm_mask[:, None] & rn_mask[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        K2, N = y.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _mm_fmod_kernel[grid](x, y, out, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
