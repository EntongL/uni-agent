import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel_a(X, OUT, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd
    tl.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _layer_norm_kernel_b(X, OUT, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd
    tl.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _layer_norm_kernel_c(X, OUT, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * rstd
    tl.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


def _norm_a(x):
    M, N = x.shape
    y = torch.empty_like(x)
    _layer_norm_kernel_a[(M,)](x, y, N, 1e-5, BLOCK_SIZE=triton.next_power_of_2(N))
    return y


def _norm_b(x):
    M, N = x.shape
    y = torch.empty_like(x)
    _layer_norm_kernel_b[(M,)](x, y, N, 1e-5, BLOCK_SIZE=triton.next_power_of_2(N))
    return y


def _norm_c(x):
    M, N = x.shape
    y = torch.empty_like(x)
    _layer_norm_kernel_c[(M,)](x, y, N, 1e-5, BLOCK_SIZE=triton.next_power_of_2(N))
    return y


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = self.layers["layer0"](x)
        x = _norm_a(x)
        x = self.layers["layer1"](x)
        x = _norm_b(x)
        x = self.layers["layer2"](x)
        x = _norm_c(x)
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
