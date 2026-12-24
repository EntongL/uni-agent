import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_ln_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    n_rows,
    X_COLS: tl.constexpr,
    OUT_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = tl.load(x_ptr + row * X_COLS + tl.arange(0, X_COLS))
    # y[o] = sum_i W[o,i]*x[i] + B[o]
    o = tl.arange(0, OUT_COLS)
    w = tl.load(w_ptr + o[:, None] * X_COLS + tl.arange(0, X_COLS)[None, :])
    acc = tl.sum(w * x_row[None, :], axis=1)
    b = tl.load(b_ptr + o)
    y = acc + b
    mean = tl.sum(y, axis=0) / OUT_COLS
    centered = y - mean
    var = tl.sum(centered * centered, axis=0) / OUT_COLS
    inv = tl.math.rsqrt(var + 1e-5)
    y_norm = centered * inv
    tl.store(out_ptr + row * OUT_COLS + o, y_norm)


def _linear_ln(x, weight, bias, x_cols, out_cols):
    n_rows = x.shape[0]
    out = torch.empty((n_rows, out_cols), dtype=x.dtype, device=x.device)
    _linear_ln_kernel[(n_rows,)](
        x, weight, bias, out, n_rows,
        X_COLS=x_cols, OUT_COLS=out_cols,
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
            x = _linear_ln(x, layer.weight, layer.bias, layer.in_features, layer.out_features)
        return x
