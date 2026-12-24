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
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + row * N + cols, y, mask=mask)


def _layer_norm(x, eps=1e-5):
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    n_rows, N = x2.shape
    y = torch.empty_like(x2)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _layer_norm_kernel[(n_rows,)](x2, y, N, eps, BLOCK_SIZE=BLOCK_SIZE)
    return y.reshape(orig_shape)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            x = layer(x)
            x = _layer_norm(x, 1e-5)
        return x
