import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    x_len, values_len,
    BLOCK_X: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # Each program handles one row of the output (one element of y)
    # out[i, j] = (x[j] is in values)
    # Since grid_x[i, j] = x[j] for all i, every row is identical.
    # We compute the isin result for x once and store it for each row.
    row = tl.program_id(0)
    x_off = tl.arange(0, BLOCK_X)
    x_mask = x_off < x_len
    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=-1)
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < values_len
    v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=-2)
    # check if each x_val matches any value
    match = (x_vals[None, :] == v_vals[:, None])
    result = tl.max(match.to(x_vals.dtype), axis=0)
    out_vals = (result != 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * x_len + x_off, out_vals, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        values_len = values.shape[0]
        out = torch.empty((y_len, x_len), dtype=torch.bool, device=x.device)
        BLOCK_X = triton.next_power_of_2(x_len)
        BLOCK_V = triton.next_power_of_2(values_len)
        grid = (y_len,)
        _meshgrid_isin_kernel[grid](x, values, out, x_len, values_len,
                                    BLOCK_X=BLOCK_X, BLOCK_V=BLOCK_V)
        return out
