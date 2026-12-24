import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(B + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    out_offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(Out + out_offs, result, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _layernorm_kernel(X, Out, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd
    tl.store(Out + row * N + offs, y.to(tl.float32), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self._num_layers = num_layers
        self._input_dim = input_dim
        self._hidden_dim = hidden_dim
        self.eps = 1e-5

    def _layer_weights(self):
        for key in sorted(self._modules.keys()):
            module = self._modules[key]
            yield module.weight, module.bias

    def forward(self, x):
        for w, b in self._layer_weights():
            x = self._linear(x, w, b)
            x = self._layernorm(x)
        return x

    def _linear(self, x, w, b):
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BM = 32
        BN = 32
        BK = 32
        grid = ((M + BM - 1) // BM * ((N + BN - 1) // BN),)
        _linear_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out

    def _layernorm(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        block = _next_pow2(N)
        _layernorm_kernel[(M,)](x, out, N, self.eps, BLOCK=block)
        return out
