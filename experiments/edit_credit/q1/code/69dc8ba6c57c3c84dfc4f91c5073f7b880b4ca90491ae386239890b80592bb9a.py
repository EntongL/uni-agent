import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_div_kernel(x, out, batch_size, size, n, diagonal):
    batch = tl.program_id(0)
    row = tl.program_id(1)
    cols = tl.arange(0, size)
    xp = x + batch * size * size + row * size + cols
    x_val = tl.load(xp)
    keep = (cols - row) <= diagonal
    val = tl.where(keep, x_val / n, 0)
    tl.store(out + batch * size * size + row * size + cols, val)


class ModelNew(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        batch_size, size, size2 = x.shape
        out = torch.empty_like(x)
        _tril_div_kernel[(batch_size, size)](x, out, batch_size, size, self.n, self.n)
        return out
