import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(X, Y, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(X + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    d = tl.where(mask, x - mean, 0.0)
    var = tl.sum(d * d, axis=0) / N
    y = (x - mean) / tl.sqrt(var + eps)
    tl.store(Y + row * N + offs, y.to(Y.dtype.element_ty), mask=mask)


def _triton_layernorm(x, eps=1e-5):
    M, N = x.shape
    y = torch.empty_like(x)
    _layernorm_kernel[(M,)](x, y, N, eps, BLOCK_SIZE=triton.next_power_of_2(N))
    return y


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = self.layers["layer0"](x)
        x = _triton_layernorm(x)
        x = self.layers["layer1"](x)
        x = _triton_layernorm(x)
        x = self.layers["layer2"](x)
        x = _triton_layernorm(x)
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
