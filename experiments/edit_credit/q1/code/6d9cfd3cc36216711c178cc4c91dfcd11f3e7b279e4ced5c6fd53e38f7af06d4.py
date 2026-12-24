import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, y_ptr, values_ptr, out_ptr,
    x_len, y_len, values_len,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # torch.meshgrid(x, y) with default indexing='ij':
    #   grid_x has shape [x_len, y_len], grid_x[i, j] = x[i]
    #   grid_y has shape [x_len, y_len], grid_y[i, j] = y[j]
    # isin_values = torch.isin(grid_x, values)
    #   isin_values[i, j] = (x[i] is in values)
    # So each row i is the same: isin_values[i, :] = (x[i] in values)
    row = tl.program_id(0)
    if row >= x_len:
        return
    # load x[row]
    x_val = tl.load(x_ptr + row)
    # load all values and check if x_val is among them
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < values_len
    v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)
    match = (x_val == v_vals)
    result = tl.max(match.to(v_vals.dtype))
    out_val = (result != 0).to(out_ptr.dtype.element_ty)
    # store the same value across the entire row
    y_off = tl.arange(0, BLOCK_Y)
    y_mask = y_off < y_len
    tl.store(out_ptr + row * y_len + y_off, tl.full([BLOCK_Y], out_val, dtype=out_ptr.dtype.element_ty), mask=y_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        values_len = values.shape[0]
        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)
        BLOCK_V = triton.next_power_of_2(values_len)
        BLOCK_Y = triton.next_power_of_2(y_len)
        grid = (x_len,)
        _meshgrid_isin_kernel[grid](x, y, values, out, x_len, y_len, values_len,
                                    BLOCK_X=1, BLOCK_Y=BLOCK_Y, BLOCK_V=BLOCK_V)
        return out
