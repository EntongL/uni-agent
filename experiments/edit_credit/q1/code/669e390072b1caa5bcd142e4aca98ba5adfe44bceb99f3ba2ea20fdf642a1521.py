import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, Bias, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        mask_k = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # W is (N, K); we need W[offs_n, offs_k]
        w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]

    out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = torch.clone(x)
        out = torch.empty((x.shape[0], self.out_features),
                          device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BM = 32
        BN = 32
        BK = 32
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _linear_kernel[grid](x, self.linear.weight, self.bias, out,
                             M, N, K, BM=BM, BN=BN, BK=BK)
        return out
