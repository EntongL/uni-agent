import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    x_rows,
    IN_DIM: tl.constexpr, OUT_DIM: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr, IN_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK

    rows = tl.minimum(ROWS_PER_BLOCK, x_rows - row_start)
    row_idx = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = tl.arange(0, ROWS_PER_BLOCK) < rows

    out_col = tl.arange(0, OUT_DIM)
    bias = tl.load(b_ptr + out_col)  # [OUT_DIM]

    # Accumulate y = x @ W^T + b by tiling over IN_DIM
    # y[rows, out] = sum_in x[rows, in] * w[out, in]
    acc = tl.zeros((ROWS_PER_BLOCK, OUT_DIM), dtype=tl.float32)

    for in_off in range(0, IN_DIM, IN_TILE):
        in_col = in_off + tl.arange(0, IN_TILE)
        x_tile = tl.load(x_ptr + (row_idx[:, None] * IN_DIM) + in_col[None, :],
                         mask=row_mask[:, None], other=0.0)  # [ROWS, IN_TILE]
        # w_tile: w[out, in] for in in [in_off, in_off+IN_TILE)
        w_tile = tl.load(w_ptr + out_col[:, None] * IN_DIM + in_col[None, :])  # [OUT_DIM, IN_TILE]
        # acc += x_tile @ w_tile^T: [ROWS, IN_TILE] @ [IN_TILE, OUT_DIM]
        acc += tl.dot(x_tile, tl.trans(w_tile))

    y = acc + bias[None, :]

    # Layer norm over OUT_DIM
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
        ROWS_PER_BLOCK = 16
        IN_TILE = 32
        grid = (triton.cdiv(rows, ROWS_PER_BLOCK),)
        cur = x
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            in_dim = self.input_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            out = torch.empty((rows, out_dim), device=x.device, dtype=cur.dtype)
            _linear_kernel[grid](
                cur, layer.weight, layer.bias, out,
                rows,
                IN_DIM=in_dim, OUT_DIM=out_dim,
                ROWS_PER_BLOCK=ROWS_PER_BLOCK, IN_TILE=IN_TILE,
                num_warps=4,
            )
            cur = out
        return cur
