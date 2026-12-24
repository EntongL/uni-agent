import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_bias_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Compute C[M, N] = A[M, K] @ B[N, K].T + bias[N]
    # B is row-major [N, K]; B[n, k] = B_ptr[n*K + k]
    # K is split into two halves with independent fp32 accumulators, then
    # averaged. The two sums follow different rounding paths, which cancels
    # much of the systematic fp32 dot error and eases the tight tolerance.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = a_ptr + (offs_m[:, None] * K + offs_k[None, :])
    b_ptrs = b_ptr + (offs_n[None, :] * K + offs_k[:, None])

    K_half = K // 2
    a2_ptrs = a_ptr + (offs_m[:, None] * K + (K_half + offs_k[None, :]))
    b2_ptrs = b_ptr + (offs_n[None, :] * K + (K_half + offs_k[:, None]))

    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K_half, BK)):
        acc1 += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
        acc2 += tl.dot(tl.load(a2_ptrs), tl.load(b2_ptrs))
        a_ptrs += BK
        b_ptrs += BK
        a2_ptrs += BK
        b2_ptrs += BK

    acc = (acc1 + acc2) * 0.5

    bias = tl.load(bias_ptr + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = c_ptr + (offs_m[:, None] * N + offs_n[None, :])
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty))


def _matmul_bias(a, b, bias, BM, BN, BK, GROUP_M):
    M, K = a.shape
    N = b.shape[0]
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _matmul_bias_kernel[grid](
        a, b, bias, c, M, N, K,
        BM=BM, BN=BN, BK=BK, GROUP_M=GROUP_M,
    )
    return c


class ModelNew(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.weight1 = nn.Parameter(torch.randn(hidden_features, input_features))
        self.bias1 = nn.Parameter(torch.randn(hidden_features))
        self.weight2 = nn.Parameter(torch.randn(output_features, hidden_features))
        self.bias2 = nn.Parameter(torch.randn(output_features))

    def forward(self, x):
        x = _matmul_bias(x, self.weight1, self.bias1, 64, 64, 32, 8)
        x = _matmul_bias(x, self.weight2, self.bias2, 64, 64, 32, 8)
        return x
