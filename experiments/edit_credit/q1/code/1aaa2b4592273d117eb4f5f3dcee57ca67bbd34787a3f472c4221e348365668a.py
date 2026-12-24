import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(x_ptr, y_ptr, out_ptr, n_rows, rows_per_block, BLOCK: tl.constexpr):
    row0 = tl.program_id(0) * rows_per_block
    for r in range(row0, row0 + rows_per_block):
        cols = tl.arange(0, BLOCK)
        x = tl.load(x_ptr + r * n_rows + cols)
        y = tl.load(y_ptr + r * n_rows + cols)
        mx = tl.max(x, 0)
        lx = x - (mx + tl.log(tl.sum(tl.exp(x - mx), 0)))
        my = tl.max(y, 0)
        ly = y - (my + tl.log(tl.sum(tl.exp(y - my), 0)))
        tl.store(out_ptr + r * n_rows + cols, (lx == ly).to(x.dtype))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = shape[0] * shape[1]
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        rows_per_block = 16
        grid = (flat // rows_per_block,)
        _logsoftmax_eq_kernel[grid](x, y, out, shape[-1], rows_per_block, BLOCK=shape[-1])
        return out
