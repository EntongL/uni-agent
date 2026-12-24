import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_softplus_sum_kernel(
    x_ptr, wt_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # wt is contiguous (K, N): wt[k, n] at k * N + n
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        wt = tl.load(wt_ptr + offs_k[:, None] * N + offs_n[None, :],
                     mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x, wt)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    sp = tl.log(1.0 + tl.exp(acc))
    mish = acc * tl.math.tanh(sp)
    result = tl.log(1.0 + tl.exp(mish))

    total = tl.sum(result)
    tl.store(out_ptr, total)


class ModelNew(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, hidden_features)
        self.mish = nn.Mish()
        self.softplus = nn.Softplus()

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        out = torch.empty((), device=x.device, dtype=torch.float32)
        grid = (1,)
        _linear_mish_softplus_sum_kernel[grid](
            x, weight.t().contiguous(), bias, out,
            M, N, K,
            BLOCK_M=16, BLOCK_N=32, BLOCK_K=32,
            num_warps=4,
        )
        return out
