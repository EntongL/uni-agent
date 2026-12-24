import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_batchnorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_rows, in_features,
    negative_slope,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    # Load the full row for statistics
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    row_data = tl.load(x_ptr + row * in_features + offs, mask=mask, other=0.0)
    # LeakyReLU
    y = tl.where(row_data >= 0, row_data, row_data * negative_slope)
    # BatchNorm1d: normalize across the batch (rows) for each feature
    # mean/var over rows for each column
    # We compute per-column stats by reducing over the batch dimension.
    # Since each program handles one row, we need cross-program reduction.
    # Instead, do a two-pass approach: this kernel computes per-row output
    # using precomputed mean/var passed in. But we can't easily do that.
    # Alternative: single kernel that loads all rows.
    # For in_features=512, num_rows=16, total=8192 elements.
    # Let's just compute stats here by loading all rows.
    # Actually, let's use a different strategy: compute mean and var
    # by having each program load the entire column for its assigned features.

    # Simpler: since the tensor is small (16x512), load everything in one program.
    # But the grid is num_rows. Let's restructure.
    # For now, store y and compute stats in a separate reduction.
    # Actually, let's just do it all in one kernel with grid=1.


@triton.jit
def _leaky_relu_batchnorm_kernel_v2(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_rows, in_features,
    negative_slope,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    # Single program handles the entire tensor (small: 16x512)
    row_offs = tl.arange(0, BLOCK_ROWS)
    col_offs = tl.arange(0, BLOCK_COLS)
    row_mask = row_offs < num_rows
    col_mask = col_offs < in_features
    mask = row_mask[:, None] & col_mask[None, :]

    # Load input
    x = tl.load(x_ptr + row_offs[:, None] * in_features + col_offs[None, :],
                mask=mask, other=0.0)

    # LeakyReLU
    y = tl.where(x >= 0, x, x * negative_slope)

    # BatchNorm1d: mean and var over the batch (row) dimension for each feature
    mean = tl.sum(y, axis=0) / num_rows
    var = tl.sum((y - mean) * (y - mean), axis=0) / num_rows
    # Normalize
    inv_std = 1.0 / tl.sqrt(var + 1e-5)
    normalized = (y - mean) * inv_std

    # Affine transform
    w = tl.load(weight_ptr + col_offs, mask=col_mask, other=1.0)
    b = tl.load(bias_ptr + col_offs, mask=col_mask, other=0.0)
    result = normalized * w[None, :] + b[None, :]

    tl.store(out_ptr + row_offs[:, None] * in_features + col_offs[None, :],
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.scaling_factor = scaling_factor
        self.affine = affine
        # Register weight and bias like BatchNorm1d
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        num_rows = x.shape[0]
        in_features = x.shape[1]
        out = torch.empty_like(x)
        BLOCK_ROWS = triton.next_power_of_2(num_rows)
        BLOCK_COLS = triton.next_power_of_2(in_features)
        _leaky_relu_batchnorm_kernel_v2[(1,)](
            x, self.weight, self.bias, out,
            num_rows, in_features,
            self.scaling_factor,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLS=BLOCK_COLS,
        )
        return out
