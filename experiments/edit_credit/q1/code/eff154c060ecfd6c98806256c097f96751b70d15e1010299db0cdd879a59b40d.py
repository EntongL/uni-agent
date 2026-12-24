import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    x_cols, out_cols, n_rows,
    x_row_stride, out_row_stride,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    # Load the input row [x_cols]
    x_row = tl.load(x_ptr + row * x_row_stride + tl.arange(0, x_cols))
    # Load weight [out_cols, x_cols] (row-major: w[o, i] at w + o * x_cols + i)
    acc = tl.zeros((out_cols,), dtype=x_row.dtype)
    for o in tl.range(0, out_cols):
        w_row = tl.load(w_ptr + o * x_cols + tl.arange(0, x_cols))
        acc += tl.sum(w_row * x_row, axis=0)
    b_row = tl.load(b_ptr + tl.arange(0, out_cols))
    y = acc + b_row
    # Layer norm over the full output row (out_cols == hidden_dim)
    mean = tl.sum(y, axis=0) / out_cols
    centered = y - mean
    var = tl.sum(centered * centered, axis=0) / out_cols
    inv = tl.math.rsqrt(var + 1e-5)
    y_norm = centered * inv
    tl.store(out_ptr + row * out_row_stride + tl.arange(0, out_cols), y_norm)


def _linear_ln(x, weight, bias, out_cols):
    n_rows = x.shape[0]
    out = torch.empty((n_rows, out_cols), dtype=x.dtype, device=x.device)
    x_cols = x.shape[1]
    grid = (n_rows,)
    _linear_ln_kernel[grid](
        x, weight, bias, out,
        x_cols, out_cols, n_rows,
        x.stride(0), out.stride(0),
        BLOCK_N=out_cols,
        num_warps=4,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        for layer in self.layers.values():
            x = _linear_ln(x, layer.weight, layer.bias, layer.out_features)
        return x
