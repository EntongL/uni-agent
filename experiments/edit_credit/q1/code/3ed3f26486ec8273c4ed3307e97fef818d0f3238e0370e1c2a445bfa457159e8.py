import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(X, Y, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + row * N + offs, y.to(Y.dtype.element_ty), mask=mask)


def _triton_layer_norm(x, eps=1e-5):
    x = x.contiguous()
    shape = x.shape
    n = shape[-1]
    y = torch.empty_like(x)
    x2 = x.view(-1, n)
    y2 = y.view(-1, n)
    BLOCK_SIZE = triton.next_power_of_2(n)
    _layer_norm_kernel[(x2.shape[0],)](x2, y2, eps, n, BLOCK_SIZE=BLOCK_SIZE)
    return y.view(shape)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            x = layer(x)
            x = _triton_layer_norm(x)
        return x
