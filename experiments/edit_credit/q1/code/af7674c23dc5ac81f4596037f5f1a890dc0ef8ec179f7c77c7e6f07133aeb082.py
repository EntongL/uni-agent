import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(X, Y, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    base = row * N
    x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + base + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        for layer in self.layers.values():
            x = F.linear(x, layer.weight, layer.bias)
            y = torch.empty_like(x)
            M, N = x.shape
            BLOCK_SIZE = triton.next_power_of_2(N)
            _layer_norm_kernel[(M,)](x, y, N, self.eps, BLOCK_SIZE=BLOCK_SIZE)
            x = y
        return x
