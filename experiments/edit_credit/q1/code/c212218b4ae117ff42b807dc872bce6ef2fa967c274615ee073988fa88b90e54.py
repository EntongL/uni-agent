import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(x_ptr, out_ptr, n_rows, n_cols,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    idx = row * n_cols + col * BLOCK + tl.arange(0, BLOCK)
    mask = (col * BLOCK + tl.arange(0, BLOCK)) < n_cols
    x = tl.load(x_ptr + idx, mask=mask)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n_classes, split_sizes):
        super().__init__()
        self.split_sizes = split_sizes
        self.n_classes = n_classes

    def forward(self, x):
        n_rows, n_cols = x.shape
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (n_rows, triton.cdiv(n_cols, BLOCK))
        _softplus_kernel[grid](x, out, n_rows, n_cols, BLOCK=BLOCK)
        a = out.narrow(1, 0, self.split_sizes[0])
        b = out.narrow(1, self.split_sizes[0], self.split_sizes[1])
        return (a, b)
