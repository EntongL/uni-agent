import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT,
                   M, K, N,
                   BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x_ptrs = X + (offs_m[:, None] * K) + (k + offs_k)[None, :]
        w_ptrs = W + (k + offs_k)[:, None] * N + offs_n[None, :]
        x = tl.load(x_ptrs, mask=mask_m[:, None] & ((k + offs_k) < K)[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=((k + offs_k) < K)[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x, w, acc)

    b = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc = acc + b[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _layernorm_kernel(X, OUT,
                      N, eps,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(OUT + row * N + cols, y.to(OUT.dtype.element_ty), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _init_linear(linear, in_features, out_features):
    # Match torch.nn.Linear default init (kaiming_uniform_, a=sqrt(5)) so that,
    # under the same global RNG seed, the weights are identical to the reference.
    nn.init.kaiming_uniform_(linear.weight, a=5 ** 0.5)
    bound = 1.0 / (in_features ** 0.5)
    nn.init.uniform_(linear.bias, -bound, bound)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict()
        for i in range(num_layers):
            in_f = input_dim if i == 0 else hidden_dim
            lin = nn.Linear(in_f, hidden_dim)
            _init_linear(lin, in_f, hidden_dim)
            self.layers.add_module(f"layer{i}", lin)

    def forward(self, x):
        x = x.contiguous()
        eps = 1e-5
        for layer in self.layers.values():
            W = layer.weight
            B = layer.bias
            M, K = x.shape
            N = W.shape[0]
            out = torch.empty((M, N), dtype=x.dtype, device=x.device)
            BM = min(16, M)
            BN = min(16, _next_pow2(N))
            BK = min(16, _next_pow2(K))
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _linear_kernel[grid](x, W, B, out, M, K, N, BM=BM, BK=BK, BN=BN)
            y = torch.empty((M, N), dtype=x.dtype, device=x.device)
            _layernorm_kernel[(M,)](out, y, N, eps, BLOCK=_next_pow2(N))
            x = y
        return x
