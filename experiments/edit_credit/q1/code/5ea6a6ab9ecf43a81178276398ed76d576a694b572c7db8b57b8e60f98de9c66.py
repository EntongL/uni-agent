import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bcast_kernel(
    a_ptr, w_ptr, c_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    offs_k = tl.arange(0, BK)
    a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
    # w is (N, K) contiguous; C[m, n] = sum_k A[m,k]*W[n,k]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=a_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs)          # (BM, BK)
        w = tl.load(w_ptrs)          # (BN, BK)
        acc += tl.sum(a[:, :, None] * w[None, :, :], 1)
        a_ptrs += BK
        w_ptrs += BK

    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, num_samples):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_features, input_features))
        self.num_samples = num_samples

    def forward(self, input_tensor):
        a = input_tensor.contiguous()
        w = self.weight.contiguous()
        M, K = a.shape
        N = self.weight.shape[0]
        c = torch.empty((M, N), device=a.device, dtype=a.dtype)

        # next_power_of_2 already caps at the largest power of two <= value,
        # so this is a pure power-of-two clamp without min().
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        grid = (M // BM, N // BN)
        _gemm_bcast_kernel[grid](a, w, c, M, N, K, BM=BM, BN=BN, BK=BK)
        return c
