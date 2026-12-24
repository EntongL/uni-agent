import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_layernorm_kernel(X, W, B, Y, K: tl.constexpr, N: tl.constexpr,
                             eps: tl.constexpr,
                             BK: tl.constexpr, BN: tl.constexpr):
    # Fused pass per row: y = x @ W^T + b, then y = (y - mean) / sqrt(var + eps).
    row = tl.program_id(0)

    offs_k = tl.arange(0, BK)
    offs_n = tl.arange(0, BN)
    mask_k = offs_k < K
    mask_n = offs_n < N

    x = tl.load(X + row * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    # W is (N, K) row-major: W[n, k] lives at W + n * K + k.  acc[n] = sum_k x[k] * W[n, k].
    w = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
    acc = tl.sum(x[None, :] * w, axis=1)

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    acc += bias

    mean = tl.sum(acc, axis=0) / N
    d = acc - mean
    var = tl.sum(d * d, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = d * rstd

    tl.store(Y + row * N + offs_n, y.to(Y.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        x = x.contiguous()
        eps = 1e-5
        # One fused kernel launch per layer, one program per row.
        for layer in self.layers.values():
            weight = layer.weight
            bias = layer.bias
            M, K = x.shape
            N = weight.shape[0]
            y = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BK = 1 << triton.cdiv(K, 1024)
            BN = 1 << triton.cdiv(N, 1024)
            _linear_layernorm_kernel[(M,)](x, weight, bias, y, K=K, N=N, eps=eps,
                                           BK=BK, BN=BN)
            x = y
        return x
