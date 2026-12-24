import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(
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
    for _k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a_mask = offs_k[None, :] < K
        b_mask = offs_k[:, None] < K
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K
        b_ptrs += BLOCK_SIZE_K * N

    acc = -acc
    c_ptrs = C + (offs_m[:, None] * N) + offs_n[None, :]
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        M, K = x.shape
        N = w.shape[1]

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        def _pow2ceil(v):
            p = 16
            while p < v:
                p *= 2
            return p

        BLOCK_SIZE_M = _pow2ceil(M)
        BLOCK_SIZE_N = _pow2ceil(N)
        BLOCK_SIZE_K = _pow2ceil(K)

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _mm_neg_kernel[grid](
            x, w, out,
            M, N, K,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )
        return out
