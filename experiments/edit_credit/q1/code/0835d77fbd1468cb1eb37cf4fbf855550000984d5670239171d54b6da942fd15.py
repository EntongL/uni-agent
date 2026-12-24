import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _layer_norm_kernel(
    X, Y,
    n_rows, n_cols, eps,
    ROWS_PER_BLOCK: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid = tl.program_id(0)

    # Row tiles handled by this program (robust when rows < grid).
    rows = pid * ROWS_PER_BLOCK + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_COLS)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]

    x_ptr = X + rows[:, None] * n_cols + cols[None, :]
    x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=1) / n_cols
    xc = tl.where(mask, x - mean[:, None], 0.0)
    var = tl.sum(xc * xc, axis=1) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd[:, None]
    y_ptr = Y + rows[:, None] * n_cols + cols[None, :]
    tl.store(y_ptr, y.to(Y.dtype.element_ty), mask=mask)


def _layer_norm(x, n_cols, eps, out):
    n_rows = x.shape[0]
    BLOCK_COLS = triton.next_power_of_2(n_cols)
    ROWS_PER_BLOCK = 1
    grid = (triton.cdiv(n_rows, ROWS_PER_BLOCK),)
    _layer_norm_kernel[grid](x, out, n_rows, n_cols, eps,
                             ROWS_PER_BLOCK=ROWS_PER_BLOCK, BLOCK_COLS=BLOCK_COLS)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {
                f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim)
                for i in range(num_layers)
            }
        )

    def forward(self, x):
        eps = 1e-5
        for layer in self.layers.values():
            x = layer(x)
            n_cols = x.shape[-1]
            x = _layer_norm(x, n_cols, eps, torch.empty_like(x))
        return x


num_layers = 3
input_dim = 128
hidden_dim = 64


def get_inputs():
    return [torch.randn(64, input_dim)]


def get_init_inputs():
    return [num_layers, input_dim, hidden_dim]
