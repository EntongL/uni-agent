import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K], we need [BK, BN]
        w = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    out_ptrs = out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


def _next_pow2(v):
    n = 1
    while n < v:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.randn(out_features, in_features)
        self.bias = torch.randn(bias_shape)

    def forward(self, x):
        x = torch.clone(x)
        M = x.shape[0]
        K = self.in_features
        N = self.out_features
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = _next_pow2(M)
        BN = _next_pow2(N)
        BK = _next_pow2(K)
        grid = ((M // BM) * (N // BN),)
        _linear_kernel[grid](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
