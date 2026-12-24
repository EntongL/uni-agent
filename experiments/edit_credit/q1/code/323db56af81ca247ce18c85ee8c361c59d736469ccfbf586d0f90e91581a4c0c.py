import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instancenorm1d_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    N, C, L, eps,
    BLOCK_L: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    base = x_ptr + n * C * L + c * L

    # compute mean and variance over the length dimension
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        mask = offs < L
        vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)

    mean = total / L
    var = total_sq / L - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # normalize and apply affine
    for start in range(0, L, BLOCK_L):
        offs = start + tl.arange(0, BLOCK_L)
        mask = offs < L
        vals = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        norm = (vals - mean) * rstd
        w = tl.load(weight_ptr + c).to(tl.float32)
        b = tl.load(bias_ptr + c).to(tl.float32)
        result = norm * w + b
        tl.store(out_ptr + n * C * L + c * L + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, L = x.shape
        grid = (N, C)
        _instancenorm1d_kernel[grid](
            x, self.weight, self.bias, out,
            N, C, L, self.eps,
            BLOCK_L=128,
        )
        return out
