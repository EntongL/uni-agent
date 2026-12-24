import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, y_ptr, values_ptr, out_ptr,
    x_len, y_len, values_len,
    TILE: tl.constexpr,
):
    # Each program handles a tile of the output grid.
    # Output shape is (y_len, x_len)
    # out[i, j] = (x[j] in values)
    row_start = tl.program_id(0) * TILE
    col_start = tl.program_id(1) * TILE

    row_off = row_start + tl.arange(0, TILE)
    col_off = col_start + tl.arange(0, TILE)

    row_mask = row_off < y_len
    col_mask = col_off < x_len
    mask = row_mask[:, None] & col_mask[None, :]

    # Load x values for this column tile
    x_vals = tl.load(x_ptr + col_off, mask=col_mask, other=0)

    # For each value in x, check if it's in values
    # isin check: for each x_val, check if any value in values equals x_val
    # We iterate over values in chunks
    result = tl.zeros((TILE, TILE), dtype=tl.int32)

    for v_start in range(0, values_len, TILE):
        v_off = v_start + tl.arange(0, TILE)
        v_mask = v_off < values_len
        v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)
        # Compare x_vals (col) with v_vals
        # x_vals shape: (TILE,), v_vals shape: (TILE,)
        # For each column j, check if x[j] equals any v
        eq = (x_vals[None, :] == v_vals[:, None])  # (TILE, TILE)
        found = tl.max(eq.to(tl.int32), axis=0)  # (TILE,) - for each x col, is it in values?
        # Broadcast found across rows
        result += tl.zeros((TILE,), dtype=tl.int32)  # placeholder to keep types
        # We need to accumulate: result[i,j] = 1 if x[j] in values
        # Since result doesn't depend on row i, we can just use found
        # But we need to OR across value chunks
        result = tl.maximum(result, found[None, :])

    # Write output: out[i, j] = result[i, j]
    out_ptr + row_off[:, None] * x_len + col_off[None, :]
    tl.store(
        out_ptr + row_off[:, None] * x_len + col_off[None, :],
        result.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        out = torch.empty((y_len, x_len), dtype=torch.bool, device=x.device)
        # Use a single program since inputs are small
        _meshgrid_isin_kernel[(1, 1)](x, y, values, out, x_len, y_len, values.shape[0], TILE=32)
        return out
