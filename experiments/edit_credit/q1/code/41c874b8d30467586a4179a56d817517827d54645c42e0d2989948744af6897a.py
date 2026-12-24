import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, rows, cols, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # x shape: (1, 3, rows, cols); we process the last two dims, broadcast over chan
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_ch = tl.program_id(2)

    r_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = r_off < rows
    c_mask = c_off < cols

    # linspace(-1, 1, cols) for grid_x indexed by column
    # linspace(-1, 1, rows) for grid_y indexed by row
    if cols > 1:
        x_val = -1.0 + 2.0 * (c_off / (cols - 1))
    else:
        x_val = tl.zeros([BLOCK_C], dtype=tl.float32) - 1.0
    if rows > 1:
        y_val = -1.0 + 2.0 * (r_off / (rows - 1))
    else:
        y_val = tl.zeros([BLOCK_R], dtype=tl.float32) - 1.0

    # x tensor layout: (1, 3, rows, cols) -> index [0, ch, r, c]
    base = x_ptr + pid_ch * rows * cols
    vals = tl.load(base + r_off[:, None] * cols + c_off[None, :],
                   mask=r_mask[:, None] & c_mask[None, :], other=0.0)
    result = vals * (x_val[None, :] * y_val[:, None])
    out_base = out_ptr + pid_ch * rows * cols
    tl.store(out_base + r_off[:, None] * cols + c_off[None, :], result,
             mask=r_mask[:, None] & c_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        out = torch.empty_like(x)
        rows = self.grid_shape[0]
        cols = self.grid_shape[1]
        BLOCK_R = 64
        BLOCK_C = 64
        grid = (triton.cdiv(rows, BLOCK_R), triton.cdiv(cols, BLOCK_C), x.shape[1])
        _scale_kernel[grid](x, out, rows, cols, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
