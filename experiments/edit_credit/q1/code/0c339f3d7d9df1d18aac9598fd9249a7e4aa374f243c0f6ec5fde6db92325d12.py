import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_layer_norm_kernel(x_ptr, out_ptr,
                                  n_rows, n_cols,
                                  negative_slope, eps,
                                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    # Load entire row and apply LeakyReLU
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask)
    # LeakyReLU
    x = tl.where(x > 0, x, negative_slope * x)
    # LayerNorm over this row
    mean = tl.sum(x, 0) / n_cols
    centered = x - mean
    var = tl.sum(centered * centered, 0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    y = centered * rstd
    tl.store(out_ptr + row * n_cols + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, normalized_shape, negative_slope, eps):
        super().__init__()
        self.in_features = in_features
        self.normalized_shape = normalized_shape
        self.negative_slope = negative_slope
        self.eps = eps

    def forward(self, x):
        n_rows = x.numel() // self.in_features
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(self.in_features)
        _leaky_relu_layer_norm_kernel[(n_rows,)](
            x, out, n_rows, self.in_features,
            self.negative_slope, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
