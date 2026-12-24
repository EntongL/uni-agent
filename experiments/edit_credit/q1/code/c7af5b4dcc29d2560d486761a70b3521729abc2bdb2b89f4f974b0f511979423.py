import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                           x_len, y_len, v_len,
                           BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
                           BLOCK_V: tl.constexpr):
    # grid over (y_blocks, x_blocks)
    y_block = tl.program_id(0)
    x_block = tl.program_id(1)

    y_start = y_block * BLOCK_Y
    x_start = x_block * BLOCK_X

    # load values once
    v_offsets = tl.arange(0, BLOCK_V)
    v_mask = v_offsets < v_len
    values = tl.load(values_ptr + v_offsets, mask=v_mask, other=0)

    # y indices for this block
    y_offsets = tl.arange(0, BLOCK_Y)
    y_mask = y_start + y_offsets < y_len
    y_vals = tl.load(y_ptr + y_start + y_offsets, mask=y_mask, other=0)

    # x indices for this block
    x_offsets = tl.arange(0, BLOCK_X)
    x_mask = x_start + x_offsets < x_len
    x_vals = tl.load(x_ptr + x_start + x_offsets, mask=x_mask, other=0)

    # isin: for each x_val, check if it's in values
    # x_vals shape: (BLOCK_X,), values shape: (BLOCK_V,)
    # result: (BLOCK_X, BLOCK_V) -> any over V
    x_expanded = x_vals[:, None]  # (BLOCK_X, 1)
    v_expanded = values[None, :]  # (1, BLOCK_V)
    isin_result = tl.any(x_expanded == v_expanded, axis=1)  # (BLOCK_X,)

    # output is (y_len, x_len) grid: grid_x[i,j] = x[j], result[i,j] = isin(x[j])
    # so for each y row, the result is the same isin_result vector
    # out shape: (y_len, x_len), out[y, x] = isin_result[x]
    y_idx = y_start + y_offsets  # (BLOCK_Y,)
    x_idx = x_start + x_offsets  # (BLOCK_X,)

    # build 2D output tile: (BLOCK_Y, BLOCK_X)
    out_tile = tl.broadcast_to(isin_result[None, :], (BLOCK_Y, BLOCK_X)).to(tl.int8)
    out_mask = (y_idx[:, None] < y_len) & (x_idx[None, :] < x_len)
    tl.store(out_ptr + y_idx[:, None] * x_len + x_idx[None, :],
             out_tile, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]

        out = torch.empty((y_len, x_len), dtype=torch.bool, device=x.device)

        BLOCK_X = 32
        BLOCK_Y = 32
        BLOCK_V = 32

        grid = ((y_len + BLOCK_Y - 1) // BLOCK_Y, (x_len + BLOCK_X - 1) // BLOCK_X)

        _meshgrid_isin_kernel[grid](
            x, y, values, out,
            x_len, y_len, v_len,
            BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y, BLOCK_V=BLOCK_V,
        )

        return out
