import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                          x_len, y_len, v_len,
                          BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
                          BLOCK_V: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    # grid_x element at (row, col) is x[row]
    x_val = tl.load(x_ptr + row)
    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < v_len
    vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)
    found = tl.max(tl.where(vals == x_val, 1, 0))
    tl.store(out_ptr + row * y_len + col, found)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        values = values.contiguous()
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]
        out = torch.empty((x_len, y_len), dtype=x.dtype, device=x.device)
        BLOCK_V = triton.next_power_of_2(v_len)
        _meshgrid_isin_kernel[(x_len, y_len)](
            x, y, values, out, x_len, y_len, v_len,
            BLOCK_X=1, BLOCK_Y=1, BLOCK_V=BLOCK_V,
        )
        return out
