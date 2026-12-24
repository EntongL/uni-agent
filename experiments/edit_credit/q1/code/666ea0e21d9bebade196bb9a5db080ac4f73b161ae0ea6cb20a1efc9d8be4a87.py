import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(x_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=0.0)
    mean = tl.sum(x) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers.values()):
            x = layer(x)
            n = x.shape[1]
            out = torch.empty_like(x)
            _layer_norm_kernel[(x.shape[0],)](
                x, out, n, 1e-5,
                BLOCK=triton.next_power_of_2(n),
            )
            x = out
        return x
