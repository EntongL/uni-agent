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

    # value of grid_x at (row, col) is x[row]
    x_val = tl.load(x_ptr + row)

    # load values and check membership
    v_offsets = tl.arange(0, BLOCK_V)
    v_mask = v_offsets < v_len
    vals = tl.load(values_ptr + v_offsets, mask=v_mask, other=0)
    found = tl.max(tl.where(vals == x_val, 1, 0), axis=0)

    # store the full row of the output (y_len columns), all equal to found
    y_offsets = tl.arange(0, BLOCK_Y)
    y_mask = y_offsets < y_len
    # out is row-major (x_len, y_len); row index = row, col index = col?
    # Actually meshgrid(x, y) default indexing='ij' gives shape (len(x), len(y))
    # grid_x[i, j] = x[i]; isin result shape (len(x), len(y))
    # program_id(0) -> i (x index), program_id(1) -> j (y index)
    # But we store per (i, j) single element. Let's just store one element.
    tl.store(out_ptr + row * y_len + col, found, mask=(col < y_len))


@triton.jit
def _meshgrid_isin_row_kernel(x_ptr, values_ptr, out_ptr,
                              x_len, y_len, v_len,
                              BLOCK_V: tl.constexpr, BLOCK_Y: tl.constexpr):
    row = tl.program_id(0)
    x_val = tl.load(x_ptr + row)
    v_offsets = tl.arange(0, BLOCK_V)
    v_mask = v_offsets < v_len
    vals = tl.load(values_ptr + v_offsets, mask=v_mask, other=0)
    found = tl.max(tl.where(vals == x_val, 1, 0), axis=0)

    y_offsets = tl.arange(0, BLOCK_Y)
    y_mask = y_offsets < y_len
    tl.store(out_ptr + row * y_len + y_offsets, tl.full([BLOCK_Y], found, dtype=tl.int32), mask=y_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        values = values.contiguous()
        x_len = x.numel()
        y_len = y.numel()
        v_len = values.numel()
        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)

        BLOCK_V = 256
        BLOCK_Y = 256
        grid = (x_len,)
        _meshgrid_isin_row_kernel[grid](
            x, values, out,
            x_len, y_len, v_len,
            BLOCK_V=BLOCK_V, BLOCK_Y=BLOCK_Y,
        )
        return out
