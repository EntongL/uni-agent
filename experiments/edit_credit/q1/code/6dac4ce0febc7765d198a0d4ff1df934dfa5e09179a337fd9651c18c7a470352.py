import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_batchnorm_kernel(x_ptr, out_ptr, weight_ptr, bias_ptr,
                                 in_features, scaling_factor, affine,
                                 BLOCK: tl.constexpr):
    # x shape: (N, in_features). BatchNorm1d normalizes over N (dim 0)
    # for each feature column. LeakyReLU applied elementwise before BN.
    col = tl.program_id(0)
    # load entire column
    offs = tl.arange(0, BLOCK)
    mask = offs < N_ROWS  # placeholder, handled below
    # We'll load the column: x[rows, col]
    # Use a loop over rows in tiles
    # Actually simpler: load full column with a mask
    pass


@triton.jit
def _leaky_relu_batchnorm_kernel_v2(x_ptr, out_ptr, weight_ptr, bias_ptr,
                                     in_features, num_rows, scaling_factor,
                                     affine, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    # Load the column in tiles, compute mean and var
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    # First pass: compute sum and sum of squares
    for start in range(0, num_rows, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_rows
        vals = tl.load(x_ptr + offs * in_features + col, mask=mask, other=0.0)
        # Apply LeakyReLU
        vals = tl.where(vals > 0, vals, vals * scaling_factor)
        total += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total / num_rows
    var = total_sq / num_rows - mean * mean
    rstd = tl.math.rsqrt(var + 1e-5)
    # Second pass: normalize and store
    for start in range(0, num_rows, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_rows
        vals = tl.load(x_ptr + offs * in_features + col, mask=mask, other=0.0)
        vals = tl.where(vals > 0, vals, vals * scaling_factor)
        normalized = (vals - mean) * rstd
        if affine:
            w = tl.load(weight_ptr + col)
            b = tl.load(bias_ptr + col)
            normalized = normalized * w + b
        tl.store(out_ptr + offs * in_features + col, normalized, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.scaling_factor = scaling_factor
        self.affine = affine
        # Match BatchNorm1d parameters
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows = x.shape[0]
        _leaky_relu_batchnorm_kernel_v2[(self.in_features,)](
            x, out, self.weight, self.bias,
            self.in_features, num_rows, self.scaling_factor,
            self.affine, BLOCK=256,
        )
        return out
