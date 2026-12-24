import torch
import triton
import triton.language as tl


@triton.jit
def _log_cumsum_kernel(x_ptr, out_ptr, N, cols: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, cols)
    total = tl.zeros((cols,), dtype=tl.float32)
    for r in range(0, row + 1):
        vals = tl.load(x_ptr + r * cols + col)
        total += tl.log(vals)
    tl.store(out_ptr + row * cols + col, total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        _log_cumsum_kernel[(rows,)](x, out, rows, cols=cols)
        return out
