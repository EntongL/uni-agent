import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_layernorm(
    x_ptr, w_ptr, b_ptr, out_ptr,
    x_rows,
    IN_DIM: tl.constexpr, OUT_DIM: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK

    rows = tl.minimum(ROWS_PER_BLOCK, x_rows - row_start)
    row_idx = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = tl.arange(0, ROWS_PER_BLOCK) < rows

    x_col = tl.arange(0, IN_DIM)
    x = tl.load(x_ptr + (row_idx[:, None] * IN_DIM) + x_col[None, :],
                mask=row_mask[:, None], other=0.0)  # [ROWS, IN_DIM]

    out_col = tl.arange(0, OUT_DIM)
    w = tl.load(w_ptr + out_col[:, None] * IN_DIM + x_col[None, :])  # [OUT_DIM, IN_DIM]
    bias = tl.load(b_ptr + out_col)  # [OUT_DIM]

    # y[rows, out] = sum over in_dim of x[rows, in] * w[out, in] + bias[out]
    # x: [ROWS, IN_DIM] -> x[:, None, :] is [ROWS, 1, IN_DIM]
    # w: [OUT_DIM, IN_DIM] -> w[None, :, :] is [1, OUT_DIM, IN_DIM]
    # product: [ROWS, OUT_DIM, IN_DIM], sum over axis 2
    y = tl.sum(x[:, None, :] * w[None, :, :], axis=2) + bias[None, :]  # [ROWS, OUT_DIM]

    mean = tl.sum(y, axis=1) / OUT_DIM
    centered = y - mean[:, None]
    var = tl.sum(centered * centered, axis=1) / OUT_DIM
    rstd = tl.math.rsqrt(var + 1e-5)
    normalized = centered * rstd[:, None]

    tl.store(out_ptr + (row_idx[:, None] * OUT_DIM) + out_col[None, :],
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
        ROWS_PER_BLOCK = 8
        grid = (triton.cdiv(rows, ROWS_PER_BLOCK),)
        cur = x
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            in_dim = self.input_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            out = torch.empty((rows, out_dim), device=x.device, dtype=cur.dtype)
            _fused_linear_layernorm[grid](
                cur, layer.weight, layer.bias, out,
                rows,
                IN_DIM=in_dim, OUT_DIM=out_dim,
                ROWS_PER_BLOCK=ROWS_PER_BLOCK,
                num_warps=4,
            )
            cur = out
        return cur
