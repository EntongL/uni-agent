import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _min_layernorm_kernel(
    x_ptr,
    scale_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    num_features,
    eps,
    affine,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_features

    x = tl.load(base + offs, mask=mask, other=0.0)
    s = tl.load(scale_ptr)
    x = tl.minimum(x, s)

    mean = tl.sum(x, 0) / num_features
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / num_features
    rstd = 1.0 / tl.sqrt(var + eps)

    if affine:
        w = tl.load(weight_ptr + offs, mask=mask, other=1.0)
        b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    else:
        w = tl.full((BLOCK_SIZE,), 1.0, dtype=x.dtype)
        b = tl.zeros((BLOCK_SIZE,), dtype=x.dtype)

    out = xc * rstd * w + b
    tl.store(out_ptr + row * num_features + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = bool(elementwise_affine)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.scale = nn.Parameter(torch.tensor([2.0]))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M = x.shape[0]
        BLOCK_SIZE = triton.next_power_of_2(self.num_features)
        _min_layernorm_kernel[(M,)](
            x,
            self.scale,
            self.weight,
            self.bias,
            out,
            self.num_features,
            self.eps,
            self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
