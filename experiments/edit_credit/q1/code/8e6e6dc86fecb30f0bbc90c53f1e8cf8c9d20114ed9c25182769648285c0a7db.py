import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _normalize_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    # x is the squeezed tensor of shape (rows, cols), row-major.
    # F.normalize(x, p=2, dim=0): normalize each column over its `rows` entries.
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < rows
    x = tl.load(x_ptr + offs * cols + col, mask=mask, other=0.0)
    norm = tl.sqrt(tl.sum(x * x))
    tl.store(out_ptr + offs * cols + col, x / norm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = torch.squeeze(x)
        out = torch.empty_like(x)
        rows = x.shape[0]
        cols = x.numel() // rows
        BLOCK = 32
        _normalize_kernel[(cols,)](x, out, rows, cols, BLOCK=BLOCK)
        return out
