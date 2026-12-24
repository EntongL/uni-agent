import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    x_len, y_len, values_len,
    TILE: tl.constexpr,
):
    # Output shape is (y_len, x_len)
    # out[i, j] = (x[j] in values)
    x_off = tl.arange(0, TILE)
    x_mask = x_off < x_len
    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=-999999)

    # Check if each x_val is in values
    found = tl.zeros((TILE,), dtype=tl.int32)
    for v_start in range(0, values_len, TILE):
        v_off = v_start + tl.arange(0, TILE)
        v_mask = v_off < values_len
        v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=-999999)
        eq = (x_vals[None, :] == v_vals[:, None]).to(tl.int32)
        col_found = tl.max(eq, axis=0)
        found = tl.maximum(found, col_found)

    # Write output: out[i, j] = found[j] for all i in [0, y_len)
    for i in range(0, y_len, TILE):
        row_off = i + tl.arange(0, TILE)
        row_mask = row_off < y_len
        mask = row_mask[:, None] & x_mask[None, :]
        out_vals = found[None, :] + tl.zeros((TILE, TILE), dtype=tl.int32)
        tl.store(
            out_ptr + row_off[:, None] * x_len + x_off[None, :],
            out_vals.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        values_len = values.shape[0]
        out = torch.zeros((y_len, x_len), dtype=torch.bool, device=x.device)
        _meshgrid_isin_kernel[(1, 1)](x, values, out, x_len, y_len, values_len, TILE=16)
        return out
