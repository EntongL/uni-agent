import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(X, W, Bias, Out, M, N,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N, BK):
        offs_k = k + tl.arange(0, BK)
        x = tl.load(X + offs_m[:, None] * N + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # W is [N, N] row-major: W[out_n, in_k]
        w = tl.load(W + offs_n[:, None] * N + offs_k[None, :])
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n)
    y = acc + bias[None, :]
    # tanh
    t = tl.math.tanh(y)
    # gelu (exact erf form)
    g = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))
    out = g.to(Out.dtype.element_ty)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        w = self.linear.weight
        bias = self.linear.bias
        N = self.input_features
        M = x.shape[0]
        BM = 32
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _linear_tanh_gelu_kernel[grid](
            x, w, bias, out, M, N,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out
