import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (reference):  out[b, m, n] = exp( sum_k x1[b, m, k] * x2[b, k, n] )
#   x1: (B, M, K) fp32, x2: (B, K, N) fp32  ->  out: (B, M, N) fp32.
#
# Canonical fused batched-GEMM template: one (m, n) tile per program, K handled
# by a device range loop with tl.dot accumulation, then tl.exp, masked store.
# Empirically this NPU build executes tl.dot-GEMM kernels stably (the scalar-load
# alternative faulted), and pointer arithmetic / exp are exact (masked-dot other=0
# reproduced the golden values). All pointer offsets are runtime values (no integer
# data_ptr casts).
@triton.jit
def _bmm_exp_kernel(X1, X2, OUT, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = X1 + (pid_b * M + offs_m[:, None]) * K + offs_k[None, :]
    b_ptrs = X2 + (pid_b * K + offs_k[:, None]) * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    acc = tl.exp(acc)
    c_ptrs = OUT + (pid_b * M + offs_m[:, None]) * N + offs_n[None, :]
    m_mask = offs_m < M
    n_mask = offs_n < N
    tl.store(c_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2
        out = torch.empty((B, M, N), device=x1.device, dtype=x1.dtype)

        BM = max(triton.next_power_of_2(M), 16)
        BN = max(triton.next_power_of_2(N), 16)
        BK = max(triton.next_power_of_2(K), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_exp_kernel[grid](x1, x2, out, M, N, K,
                              BM=BM, BN=BN, BK=BK,
                              num_warps=1, num_stages=1)
        return out
