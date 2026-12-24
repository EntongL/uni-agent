import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
                       M, N, K,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    # x is (M, K), w is (N, K) for nn.Linear (y = x @ w.T + b)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                         mask=(offs_n < N)[:, None], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add linear bias
    lin_bias = tl.load(b_ptr + offs_n, mask=(offs_n < N), other=0.0)
    result = acc + lin_bias[None, :]

    # elementwise lt with model bias
    model_bias = tl.load(bias_ptr + offs_n, mask=(offs_n < N), other=0.0)
    out = tl.less(result, model_bias[None, :])

    out_mask = (offs_m < M)[:, None] & (offs_n < N)[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out, mask=out_mask)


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
        M = x.shape[0]
        N = self._out_features
        K = self._in_features
        BM = 32
        BN = 64
        BK = 64
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        _linear_lt_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K, BM=BM, BN=BN, BK=BK,
        )
        return out
