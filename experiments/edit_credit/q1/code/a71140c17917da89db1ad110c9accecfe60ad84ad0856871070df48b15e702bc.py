import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_kernel(
    X, Y,
    n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_ptr = X + row * n_cols
    y_ptr = Y + row * n_cols

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd
    tl.store(y_ptr + offs, y.to(Y.dtype.element_ty), mask=mask)


def _layer_norm(x, n_cols, eps, out):
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    _layer_norm_fwd_kernel[(x.shape[0],)](x, out, n_cols, eps, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {
                f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
                for i in range(num_layers)
            }
        )

    def forward(self, x):
        eps = 1e-5
        for layer in self.layers.values():
            x = layer(x)
            n_cols = x.shape[-1]
            x = _layer_norm(x, n_cols, eps, torch.empty_like(x))
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
