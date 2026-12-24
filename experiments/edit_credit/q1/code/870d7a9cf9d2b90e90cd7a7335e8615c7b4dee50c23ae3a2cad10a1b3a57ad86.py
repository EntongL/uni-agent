import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_layernorm(
    x_ptr, w_ptr, b_ptr, out_ptr,
    x_rows, in_dim, out_dim,
    ROWS_PER_BLOCK: tl.constexpr, OUT_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK

    # rows handled by this program
    rows = tl.minimum(ROWS_PER_BLOCK, x_rows - row_start)
    row_idx = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = tl.arange(0, ROWS_PER_BLOCK) < rows

    # load input tile [ROWS_PER_BLOCK, in_dim] (in_dim is small, load fully)
    x_col = tl.arange(0, in_dim)
    x = tl.load(x_ptr + (row_idx[:, None] * in_dim) + x_col[None, :],
                mask=row_mask[:, None], other=0.0)

    # out_dim is small; do the full reduction over out_dim in one go
    out_col = tl.arange(0, out_dim)
    # y = x @ W^T + b   -> [ROWS_PER_BLOCK, out_dim]
    w = tl.load(w_ptr + out_col[:, None] * in_dim + x_col[None, :])  # [out_dim, in_dim]
    bias = tl.load(b_ptr + out_col)
    y = tl.dot(x, tl.trans(w)) + bias[None, :]

    # layer norm over the full feature dim (out_dim)
    mean = tl.sum(y, axis=1) / out_dim
    centered = y - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / out_dim
    rstd = tl.math.rsqrt(var + 1e-5)
    normalized = centered * rstd[:, None]

    tl.store(out_ptr + (row_idx[:, None] * out_dim) + out_col[None, :],
             normalized, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        rows = x.shape[0]
        ROWS_PER_BLOCK = 16
        grid = (triton.cdiv(rows, ROWS_PER_BLOCK),)
        cur = x
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            in_dim = self.input_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            out = torch.empty((rows, out_dim), device=x.device, dtype=cur.dtype)
            _fused_linear_layernorm[grid](
                cur, layer.weight, layer.bias, out,
                rows, in_dim, out_dim,
                ROWS_PER_BLOCK=ROWS_PER_BLOCK, OUT_TILE=out_dim,
                num_warps=4,
            )
            cur = out
        return cur
