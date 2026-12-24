import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _triple_layer_norm_kernel(
    X0, X1, X2, O0, O1, O2,
    N, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    which = tl.program_id(1)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    sel = which * 3 + 0
    base = (row + (sel >> 1)) * N
    x = tl.load(X0 + base + offs, mask=mask, other=0.0).to(tl.float32)
    sel = which * 3 + 1
    base = (row + (sel >> 1)) * N
    x = x + tl.load(X1 + base + offs, mask=mask, other=0.0).to(tl.float32)
    sel = which * 3 + 2
    base = (row + (sel >> 1)) * N
    x = x + tl.load(X2 + base + offs, mask=mask, other=0.0).to(tl.float32)
    x = x * (which + 1)

    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd

    sel = which * 3 + 0
    base = (row + (sel >> 1)) * N
    tl.store(O0 + base + offs, y.to(O0.dtype.element_ty) * (which + 1), mask=mask)
    sel = which * 3 + 1
    base = (row + (sel >> 1)) * N
    tl.store(O1 + base + offs, y.to(O1.dtype.element_ty) * (which + 1), mask=mask)
    sel = which * 3 + 2
    base = (row + (sel >> 1)) * N
    tl.store(O2 + base + offs, y.to(O2.dtype.element_ty) * (which + 1), mask=mask)


def _triple_layer_norm(x0, x1, x2):
    M, N = x0.shape
    o0 = torch.empty_like(x0)
    o1 = torch.empty_like(x1)
    o2 = torch.empty_like(x2)
    _triple_layer_norm_kernel[(M, 3)](x0, x1, x2, o0, o1, o2, N, 1e-5, BLOCK_SIZE=triton.next_power_of_2(N))
    return o0, o1, o2


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = self.layers["layer0"](x)
        y1 = self.layers["layer1"](x)
        y2 = self.layers["layer2"](y1)
        x, y1, y2 = _triple_layer_norm(x, y1, y2)
        return y2


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
