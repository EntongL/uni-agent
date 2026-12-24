import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    A_ptr, B_ptr, bias_ptr, C_ptr, out_ptr,
    batch_size, M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + pid_b * M * K + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B_ptr + pid_b * K * N + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A_ptr.dtype.element_ty)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    offs_bn = pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bias_ptr + offs_bn)
    acc = acc + bias

    c = tl.load(C_ptr + offs_bn)
    out = (acc != c)
    tl.store(out_ptr + offs_bn, out)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        batch_size, M, K = A.shape
        N = B.shape[2]

        out = torch.empty((batch_size, M, N), device=A.device, dtype=torch.bool)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), batch_size)
        _baddbmm_ne_kernel[grid](
            A, B, self.bias, C, out,
            batch_size, M, N, K,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
        return out
