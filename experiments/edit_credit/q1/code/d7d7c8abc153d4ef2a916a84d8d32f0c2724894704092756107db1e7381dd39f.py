import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_addmm_kernel(X, W, B, OUT,
                      M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        a_ptrs = X + offs_m[:, None] * K + (k0 + offs_k)[None, :]
        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W is (N, K); we need W^T[k, n] = W[n, k]
        b_ptrs = W + (k0 + offs_k)[:, None] * K + offs_n[None, :]
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, weight_shape, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = torch.exp(x)
        M, K = x.shape
        N = self.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = min(32, triton.next_power_of_2(M))
        BN = min(32, triton.next_power_of_2(N))
        BK = min(32, triton.next_power_of_2(K))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _exp_addmm_kernel[grid](x, self.weight, self.bias, out, M, N, K,
                                BM=BM, BN=BN, BK=BK)
        return out
