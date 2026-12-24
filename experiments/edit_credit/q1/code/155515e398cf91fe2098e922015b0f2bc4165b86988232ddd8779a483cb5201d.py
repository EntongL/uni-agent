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
    IN_TILE: tl.constexpr, OUT_TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * ROWS_PER_BLOCK

    rows = tl.minimum(ROWS_PER_BLOCK, x_rows - row_start)
    row_idx = row_start + tl.arange(0, ROWS_PER_BLOCK)
    row_mask = tl.arange(0, ROWS_PER_BLOCK) < rows

    # Compute y = x @ W^T + b using element-wise ops with tiling
    # y[rows, out] = sum_in x[rows, in] * w[out, in] + b[out]
    # We'll compute this in tiles to keep block sizes manageable

    # First, compute the full y matrix by accumulating over IN_DIM tiles
    # and storing to a local accumulator
    # Since we need the full y for layernorm, we compute it in two passes:
    # Pass 1: compute y and store to out_ptr temporarily (or use local acc)
    # Actually, let's just compute y directly with small enough blocks

    # Strategy: loop over OUT_DIM in tiles of OUT_TILE
    # For each out tile, loop over IN_DIM in tiles of IN_TILE
    # This keeps each 3D block at [ROWS, OUT_TILE, IN_TILE]

    # But we need the full y for layernorm stats (mean, var over all OUT_DIM)
    # So we need to either:
    # 1. Store y to memory and re-read it, or
    # 2. Compute stats in the same pass

    # Let's use approach: compute y row by row for small ROWS_PER_BLOCK
    # With ROWS_PER_BLOCK=4, OUT_DIM=64, IN_TILE=32: block is [4, 64, 32] = 8192 elements
    # That should be manageable

    # Actually, let's just do the full computation with small enough blocks
    # y[rows, out] for all out at once, but tile over in_dim

    out_col = tl.arange(0, OUT_DIM)
    bias = tl.load(b_ptr + out_col)  # [OUT_DIM]

    # Accumulate y using element-wise: for each in_tile, add x_tile * w_tile^T
    # x_tile: [ROWS, IN_TILE], w_tile: [OUT_DIM, IN_TILE]
    # contribution: x_tile[:, None, :] * w_tile[None, :, :] -> [ROWS, OUT_DIM, IN_TILE]
    # sum over IN_TILE axis

    acc = tl.zeros((ROWS_PER_BLOCK, OUT_DIM), dtype=tl.float32)
    for in_off in range(0, IN_DIM, IN_TILE):
        in_col = in_off + tl.arange(0, IN_TILE)
        x_tile = tl.load(x_ptr + (row_idx[:, None] * IN_DIM) + in_col[None, :],
                         mask=row_mask[:, None], other=0.0)  # [ROWS, IN_TILE]
        w_tile = tl.load(w_ptr + out_col[:, None] * IN_DIM + in_col[None, :])  # [OUT_DIM, IN_TILE]
        # element-wise: [ROWS, 1, IN_TILE] * [1, OUT_DIM, IN_TILE] = [ROWS, OUT_DIM, IN_TILE]
        # sum over last axis
        acc += tl.sum(x_tile[:, None, :] * w_tile[None, :, :], axis=2)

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
        ROWS_PER_BLOCK = 4
        IN_TILE = 32
        grid = (triton.cdiv(rows, ROWS_PER_BLOCK),)
        cur = x
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            in_dim = self.input_dim if i == 0 else self.hidden_dim
            out_dim = self.hidden_dim
            out = torch.empty((rows, out_dim), device=x.device, dtype=cur.dtype)
            _linear_layernorm_kernel[grid](
                cur, layer.weight, layer.bias, out,
                rows,
                IN_DIM=in_dim, OUT_DIM=out_dim,
                ROWS_PER_BLOCK=ROWS_PER_BLOCK,
                IN_TILE=IN_TILE, OUT_TILE=out_dim,
                num_warps=4,
            )
            cur = out
        return cur
