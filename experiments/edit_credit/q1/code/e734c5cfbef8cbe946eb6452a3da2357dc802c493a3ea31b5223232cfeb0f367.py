import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, Bias, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        k_off = k * BK + offs_k
        k_mask = k_off < K
        x = tl.load(X + (offs_m[:, None] * K) + k_off[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W is (N, K) in F.linear layout: out = x @ W.T
        w = tl.load(W + (offs_n[None, :] * K) + k_off[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]

    out_off = offs_m[:, None] * N + offs_n[None, :]
    tl.store(Out + out_off, result.to(Out.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


def _run_linear(x, weight, bias):
    M, K = x.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BM, BN, BK = 32, 32, 32
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _linear_kernel[grid](x, weight, bias, out, M, N, K,
                         BM=BM, BN=BN, BK=BK)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(bias_shape))

    def forward(self, x):
        return _run_linear(x, self.weight, self.bias)
