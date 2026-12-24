import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_pow_kernel(a_ptr, b_ptr, c_ptr,
                       M, N, K,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    acc = acc * acc

    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty))


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self, shape_a, shape_b):
        super(ModelNew, self).__init__()
        self.a = torch.nn.Parameter(torch.randn(*shape_a))
        self.b = torch.nn.Parameter(torch.randn(*shape_b))

    def forward(self, x):
        a = self.a
        b = self.b
        M, K = a.shape
        K2, N = b.shape

        c = torch.empty((M, N), device=a.device, dtype=a.dtype)

        BLOCK_M = _next_pow2(M)
        BLOCK_N = _next_pow2(N)
        BLOCK_K = _next_pow2(K)

        grid = (M // BLOCK_M, N // BLOCK_N)
        _matmul_pow_kernel[grid](a, b, c, M, N, K,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return c
