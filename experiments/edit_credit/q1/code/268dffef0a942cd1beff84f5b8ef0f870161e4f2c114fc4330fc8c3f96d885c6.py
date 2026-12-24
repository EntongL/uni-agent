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
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))
    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    out_ptr = Out + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, acc.to(Out.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layernorm_kernel(X, Out, N, eps: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(centered * centered) / N
    rstd = tl.math.rsqrt(var + eps)
    y = centered * rstd
    tl.store(Out + row * N + offs, y.to(Out.dtype.element_ty), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        for i, name in enumerate(self.layers):
            layer = self.layers[name]
            K = x.shape[1]
            N = layer.out_features
            M = x.shape[0]
            w = layer.weight  # [N, K]
            b = layer.bias    # [N]
            BM = 32
            BN = 32
            BK = 32
            grid = (tl.cdiv(M, BM) * tl.cdiv(N, BN),)
            _linear_kernel[grid](x, w, b, out, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
            ln_out = torch.empty_like(out)
            block = _next_pow2(N)
            _layernorm_kernel[(M,)](out, ln_out, N, eps=self.eps, BLOCK=block)
            x = ln_out
        return x
