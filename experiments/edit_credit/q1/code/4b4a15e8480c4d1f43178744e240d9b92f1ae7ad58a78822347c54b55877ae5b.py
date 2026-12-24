import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                          x_len, y_len, v_len):
    # Each program handles one row i of the output (x_len rows, y_len cols)
    i = tl.program_id(0)
    x_val = tl.load(x_ptr + i)
    cols = tl.arange(0, 16)
    # load values
    v = tl.load(values_ptr + cols, mask=cols < v_len, other=0)
    # isin: does x_val appear in values?
    match = tl.max(tl.where(v == x_val, 1, 0), axis=0)
    # output row: match for each col in y
    y_vals = tl.load(y_ptr + cols, mask=cols < y_len, other=0)
    # result is constant across the row (depends only on x_val)
    result = tl.full((16,), match, dtype=out_ptr.dtype.element_ty)
    tl.store(out_ptr + i * y_len + cols, result, mask=cols < y_len)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]
        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)
        grid = (x_len,)
        _meshgrid_isin_kernel[grid](x, y, values, out, x_len, y_len, v_len)
        return out
