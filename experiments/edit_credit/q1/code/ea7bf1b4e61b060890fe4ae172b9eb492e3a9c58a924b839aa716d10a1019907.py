import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(x_ptr, y_ptr, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)
    mean = tl.sum(x, 0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(y_ptr + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        for layer in self.layers.values():
            x = layer(x)
            y = torch.empty_like(x)
            n_cols = x.shape[-1]
            BLOCK_SIZE = triton.next_power_of_2(n_cols)
            _ln_kernel[(x.numel() // n_cols,)](x, y, n_cols, self.eps, BLOCK_SIZE=BLOCK_SIZE)
            x = y
        return x
