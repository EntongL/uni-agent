import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Operator:  result = input_tensor @ weight^T
#
# The reference computes softmax(self.weight) then torch.multinomial over it,
# but those tensors are never consumed -- only self.weight and input_tensor
# feed torch.mm(input_tensor, self.weight.t()).  That matmul is the operator.
# Implemented as a tiled Triton GEMM with a transposed-B load (tl.dot).
# ============================================================================
@triton.jit
def _mm_kernel(A, B, C, M, N, K,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]   # (BLOCK_K, BLOCK_N) tile of B^T

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=C.dtype.element_ty)
    for _k in tl.range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        input_tensor = input_tensor.contiguous()
        weight = self.weight.contiguous()
        M = input_tensor.shape[0]
        K = self.weight.shape[1]
        N = self.weight.shape[0]

        result = torch.empty((M, N), device=input_tensor.device, dtype=input_tensor.dtype)

        BLOCK_M = min(64, max(16, triton.next_power_of_2(M)))
        BLOCK_N = min(64, max(16, triton.next_power_of_2(N)))
        BLOCK_K = min(64, max(16, triton.next_power_of_2(K)))
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _mm_kernel[grid](input_tensor, weight, result, M, N, K,
                         BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return result
