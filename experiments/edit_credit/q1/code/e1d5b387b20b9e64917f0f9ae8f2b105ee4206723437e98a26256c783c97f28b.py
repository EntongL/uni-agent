import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(X, W, B, Bias, Out,
                       in_features: tl.constexpr,
                       out_features: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = out_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < 128

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_features, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # W is stored as (out_features, in_features); load W[n, k]
        w = tl.load(W + offs_n[:, None] * in_features + offs_k[None, :])
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n)
    result = acc < bias[None, :]
    out_ptrs = Out + offs_m[:, None] * out_features + offs_n[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        out = torch.empty((x.shape[0], self._out_features),
                          dtype=torch.bool, device=x.device)
        in_features = self._in_features
        out_features = self._out_features
        BM = 128
        BN = 64
        BK = 64
        num_n = out_features // BN
        grid = (x.shape[0] // BM * num_n,)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            in_features=in_features,
            out_features=out_features,
            BM=BM, BN=BN, BK=BK,
        )
        return out
