import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, y_ptr, values_ptr, out_ptr,
    x_len, y_len, values_len,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # grid_x[i, j] = x[j] for i in range(y_len), j in range(x_len)
    # out[i, j] = any(grid_x[i, j] == values[k] for k in range(values_len))
    row = tl.program_id(0)
    if row >= y_len:
        return
    # load x row
    x_off = tl.arange(0, BLOCK_X)
    x_mask = x_off < x_len
    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    # load values
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < values_len
    v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)
    # compute isin for each element in x row
    # for each x_val, check if it matches any value
    # broadcast: x_vals[None, :] vs v_vals[:, None]
    match = (x_vals[None, :] == v_vals[:, None])
    result = tl.max(match.to(x_vals.dtype), axis=0).to(out_ptr.dtype.element_ty)
    # store result
    tl.store(out_ptr + row * x_len + x_off, result, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        values_len = values.shape[0]
        out = torch.empty((y_len, x_len), dtype=torch.bool, device=x.device)
        BLOCK_X = max(16, triton.next_power_of_2(x_len))
        BLOCK_V = max(16, triton.next_power_of_2(values_len))
        grid = (y_len,)
        _meshgrid_isin_kernel[grid](x, y, values, out, x_len, y_len, values_len,
                                    BLOCK_X=BLOCK_X, BLOCK_Y=1, BLOCK_V=BLOCK_V)
        return out
