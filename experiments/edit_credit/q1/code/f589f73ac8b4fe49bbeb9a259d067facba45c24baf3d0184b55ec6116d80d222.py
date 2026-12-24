import torch
import triton
import triton.language as tl


@triton.jit
def _cummin_dim0_kernel(X, Y,
                        ROWS, COLS,
                        BLOCK_COLS: tl.constexpr):
    pid_col = tl.program_id(0)
    col_offsets = pid_col * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    col_mask = col_offsets < COLS

    # Cumulative min down rows for each column-lane. Sequential over ROWS is
    # inherent to the scan; columns are independent across programs/lanes.
    running = tl.full((BLOCK_COLS,), float('inf'), dtype=X.dtype.element_ty)
    for r in tl.range(0, ROWS):
        xr = tl.load(X + r * COLS + col_offsets, mask=col_mask, other=float('inf'))
        running = tl.minimum(running, xr)
        tl.store(Y + r * COLS + col_offsets, running, mask=col_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x2 = x.reshape(x.shape[0], -1).contiguous()
        ROWS = x2.shape[0]
        COLS = x2.shape[1]
        y2 = torch.empty_like(x2)
        BLOCK_COLS = 32
        grid = (triton.cdiv(COLS, BLOCK_COLS),)
        _cummin_dim0_kernel[grid](x2, y2, ROWS, COLS, BLOCK_COLS=BLOCK_COLS)
        return y2.reshape(x.shape)
