import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_split_kernel(
    X, Y0, Y1,
    rows, cols, c0,
    BLOCK: tl.constexpr,
):
    # 1-D kernel over rows. Each program handles one row and writes both
    # split chunks: columns [0, c0) -> Y0, columns [c0, cols) -> Y1.
    row = tl.program_id(0)
    if row >= rows:
        return
    base = row * cols
    for start in range(0, cols, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < cols
        x = tl.load(X + base + offs, mask=mask)
        y = tl.log(1.0 + tl.exp(x))
        tl.store(Y0 + base + offs, y, mask=mask & (offs < c0))
        tl.store(Y1 + base + offs, y, mask=mask & (offs >= c0))


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.softplus = nn.Softplus()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        c0 = self.split_sizes[0]
        c1 = self.split_sizes[1]
        y0 = torch.empty(rows, c0, device=x.device, dtype=x.dtype)
        y1 = torch.empty(rows, c1, device=x.device, dtype=x.dtype)
        grid = (rows,)
        _softplus_split_kernel[grid](x, y0, y1, rows, cols, c0, BLOCK=1024)
        return (y0, y1)
