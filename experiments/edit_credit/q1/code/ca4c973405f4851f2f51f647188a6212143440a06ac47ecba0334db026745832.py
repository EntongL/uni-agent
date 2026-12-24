import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                           x_len, y_len, v_len,
                           X_BLOCK: tl.constexpr, Y_BLOCK: tl.constexpr,
                           V_BLOCK: tl.constexpr):
    # grid over (x_tiles, y_tiles)
    x_tile = tl.program_id(0)
    y_tile = tl.program_id(1)

    x_start = x_tile * X_BLOCK
    y_start = y_tile * Y_BLOCK

    x_off = x_start + tl.arange(0, X_BLOCK)
    y_off = y_start + tl.arange(0, Y_BLOCK)

    x_mask = x_off < x_len
    y_mask = y_off < y_len

    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    y_vals = tl.load(y_ptr + y_off, mask=y_mask, other=0)

    # grid_x[i, j] = x[i]  (meshgrid(x, y) default indexing='ij')
    # result[i, j] = isin(grid_x[i, j], values) = isin(x[i], values)
    # So for each x value, check if it is in values.
    # Load values and compute membership for each x element.
    v_off = tl.arange(0, V_BLOCK)
    v_mask = v_off < v_len
    v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    # x_vals shape: [X_BLOCK], v_vals shape: [V_BLOCK]
    # membership: [X_BLOCK, V_BLOCK] -> any over V_BLOCK
    x_expanded = x_vals[:, None]  # [X_BLOCK, 1]
    v_expanded = v_vals[None, :]  # [1, V_BLOCK]
    matches = (x_expanded == v_expanded) & v_mask[None, :]
    isin_x = tl.max(matches.to(tl.int32), axis=1).to(tl.int8)  # [X_BLOCK]

    # out[i, j] = isin_x[i] for all j
    # out shape: [X_BLOCK, Y_BLOCK]
    out_vals = tl.broadcast_to(isin_x[:, None], (X_BLOCK, Y_BLOCK))
    out_mask = x_mask[:, None] & y_mask[None, :]
    out_off = x_off[:, None] * y_len + y_off[None, :]
    tl.store(out_ptr + out_off, out_vals, mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x_len = x.shape[0]
        y_len = y.shape[0]
        v_len = values.shape[0]

        out = torch.empty((x_len, y_len), dtype=torch.bool, device=x.device)

        X_BLOCK = 32
        Y_BLOCK = 32
        V_BLOCK = 32

        grid = ((x_len + X_BLOCK - 1) // X_BLOCK, (y_len + Y_BLOCK - 1) // Y_BLOCK)

        _meshgrid_isin_kernel[grid](
            x, y, values, out,
            x_len, y_len, v_len,
            X_BLOCK=X_BLOCK, Y_BLOCK=Y_BLOCK, V_BLOCK=V_BLOCK,
        )

        return out
