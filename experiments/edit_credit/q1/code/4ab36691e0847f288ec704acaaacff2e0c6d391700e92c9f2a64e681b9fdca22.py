import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_layernorm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    x_rows,
    IN_DIM: tl.constexpr, OUT_DIM: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    IN_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK

    rows = tl.minimum(ROWS_PER_BLOCK, x_rows - row_start)
    row_idx = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = tl.arange(0, ROWS_PER_BLOCK) < rows

    out_col = tl.arange(0, OUT_DIM)
    bias = tl.load(b_ptr + out_col)

    acc = tl.zeros((ROWS_PER_BLOCK, OUT_DIM), dtype=tl.float32)
    for in_off in range(0, IN_DIM, IN_TILE):
        in_col = in_off + tl.arange(0, IN_TILE)
        x_tile = tl.load(x_ptr + (row_idx[:, None] * IN_DIM) + in_col[None, :],
                         mask=row_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + out_col[:, None] * IN_DIM + in_col[None, :])
        acc += tl.sum(x_tile[:, None, :] * w_tile[None, :, :], axis=2)

    y = acc + bias[None, :]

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
        ROWS_PER_BLOCK = 4
        IN_TILE = 32
        grid = (triton.cdiv(rows, ROWS_PER_BLOCK),)

        out0 = torch.empty((rows, self.hidden_dim), device=x.device, dtype=x.dtype)
        _linear_layernorm_kernel[grid](
            x, self.layers["layer0"].weight, self.layers["layer0"].bias, out0,
            rows,
            IN_DIM=self.input_dim, OUT_DIM=self.hidden_dim,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK, IN_TILE=IN_TILE,
            num_warps=4,
        )

        out1 = torch.empty((rows, self.hidden_dim), device=x.device, dtype=x.dtype)
        _linear_layernorm_kernel[grid](
            out0, self.layers["layer1"].weight, self.layers["layer1"].bias, out1,
            rows,
            IN_DIM=self.hidden_dim, OUT_DIM=self.hidden_dim,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK, IN_TILE=IN_TILE,
            num_warps=4,
        )

        out2 = torch.empty((rows, self.hidden_dim), device=x.device, dtype=x.dtype)
        _linear_layernorm_kernel[grid](
            out1, self.layers["layer2"].weight, self.layers["layer2"].bias, out2,
            rows,
            IN_DIM=self.hidden_dim, OUT_DIM=self.hidden_dim,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK, IN_TILE=IN_TILE,
            num_warps=4,
        )

        return out2
