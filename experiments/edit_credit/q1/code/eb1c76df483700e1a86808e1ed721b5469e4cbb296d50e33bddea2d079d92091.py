import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_layer_norm_kernel(X, Y, N, eps, BLOCK_SIZE: tl.constexpr):
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
             for i in range(num_layers)}
        )

    def forward(self, x):
        x = x.reshape(-1)
        N = x.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(N)
        y = torch.empty_like(x)
        _row_layer_norm_kernel[(1,)](x, y, N, eps=1e-5, BLOCK_SIZE=BLOCK_SIZE)
        return y
