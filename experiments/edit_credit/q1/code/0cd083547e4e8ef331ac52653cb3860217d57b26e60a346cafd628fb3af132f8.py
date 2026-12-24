import torch
import triton
import triton.language as tl


@triton.jit
def _mm_fmod_kernel(A, B, C,
                    M, N, K,
                    sam, sak, sbk, sbn, scm, scn,
                    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + (offs_m[:, None] * sam + offs_k[None, :] * sak)
    b_ptrs = B + (offs_k[:, None] * sbk + offs_n[None, :] * sbn)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=A.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a_mask = mask_m[:, None] & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & mask_n[None, :]
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * sak
        b_ptrs += BLOCK_SIZE_K * sbk

    # fmod(acc, 2) = acc - 2 * trunc(acc / 2); trunc toward zero
    q = acc / 2.0
    qt = tl.where(q >= 0, tl.floor(q), -tl.floor(-q))
    res = acc - qt * 2.0

    c_ptrs = C + (offs_m[:, None] * scm + offs_n[None, :] * scn)
    c_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(c_ptrs, res, mask=c_mask)


def _matmul_fmod(a, b):
    M, K = a.shape
    K2, N = b.shape
    assert K == K2

    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    BLOCK_SIZE_M = min(64, triton.next_power_of_2(M))
    BLOCK_SIZE_N = min(64, triton.next_power_of_2(N))
    BLOCK_SIZE_K = min(32, triton.next_power_of_2(K))

    grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
    _mm_fmod_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N, BLOCK_SIZE_K=BLOCK_SIZE_K,
    )
    return c


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _matmul_fmod(x, y)
