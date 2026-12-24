import torch
import triton
import triton.language as tl


@triton.jit
def _isin_kernel(x_ptr, y_ptr, values_ptr, out_ptr,
                 nx, ny, nv,
                 BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr, BLOCK_V: tl.constexpr):
    pid = tl.program_id(0)
    rows_per_block = tl.cdiv(nx, BLOCK_X)
    row = pid // rows_per_block
    col = pid % rows_per_block

    x_off = row * BLOCK_X + tl.arange(0, BLOCK_X)
    y_off = col * BLOCK_Y + tl.arange(0, BLOCK_Y)

    x_mask = x_off < nx
    y_mask = y_off < ny

    x_vals = tl.load(x_ptr + x_off, mask=x_mask, other=0)
    y_vals = tl.load(y_ptr + y_off, mask=y_mask, other=0)

    # grid_x[i, j] = x[i]  (broadcast x over columns)
    grid = x_vals[:, None]  # [BLOCK_X, 1]

    any_match = tl.zeros((BLOCK_X, BLOCK_Y), dtype=tl.int1)
    v0 = tl.arange(0, BLOCK_V)
    for start in range(0, nv, BLOCK_V):
        v_off = start + v0
        v_mask = v_off < nv
        v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)  # [BLOCK_V]
        # compare grid[i] == values[v] -> [BLOCK_X, BLOCK_V]
        eq = grid == v_vals[None, :]
        any_match = any_match | tl.max(eq, axis=1)[:, None]

    out_off = x_off[:, None] * ny + y_off[None, :]
    tl.store(out_ptr + out_off, any_match.to(tl.int8), mask=x_mask[:, None] & y_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        values = values.contiguous()
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]

        out = torch.empty((nx, ny), dtype=torch.bool, device=x.device)

        BLOCK_X = 64
        BLOCK_Y = 64
        BLOCK_V = 64

        grid = (triton.cdiv(nx, BLOCK_X) * triton.cdiv(ny, BLOCK_Y),)
        _isin_kernel[grid](x, y, values, out, nx, ny, nv,
                           BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y, BLOCK_V=BLOCK_V)
        return out
