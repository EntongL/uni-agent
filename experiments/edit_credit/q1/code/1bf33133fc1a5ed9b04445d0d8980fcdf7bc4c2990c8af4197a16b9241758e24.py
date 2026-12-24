import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(X, Y, M, N, eps,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    ybase = Y + row * N
    mean = 0.0
    var = 0.0
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / N
    var = var / N - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        tl.store(ybase + idx, y.to(Y.dtype.element_ty), mask=mask)


def _layer_norm_triton(x, N, eps):
    M = x.shape[0]
    y = torch.empty_like(x)
    BLOCK = min(1024, triton.next_power_of_2(N))
    _layernorm_kernel[(M,)](x, y, M, N, eps, BLOCK=BLOCK)
    return y


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            x = layer(x)
            x = _layer_norm_triton(x, x.shape[1], 1e-5)
        return x
