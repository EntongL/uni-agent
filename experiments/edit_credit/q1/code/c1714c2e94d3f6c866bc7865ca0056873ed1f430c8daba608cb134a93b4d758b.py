import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_linear_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x: (M, K), w: (N, K), bias: (N,)
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        k_mask = offs_k < K
        xmask = m_mask[:, None] & k_mask[None, :]
        wmask = n_mask[None, :] & k_mask[:, None]
        a = tl.load(x_ptrs, mask=xmask, other=0.0)
        # fuse logical_or(x>0, x<1) -> 1.0/0.0 in float
        m = (a > 0.0) | (a < 1.0)
        a = tl.where(m, 1.0, 0.0)
        b = tl.load(w_ptrs, mask=wmask, other=0.0)
        acc += tl.dot(a, b)
        x_ptrs += BK
        w_ptrs += BK

    w_b = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += (w_b + bias)[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        weight = self.linear.weight
        w_bias = self.linear.bias
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BM = 16 if M <= 16 else 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _logical_or_linear_kernel[grid](
            x, weight, w_bias, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
