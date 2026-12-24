import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul(x, y):
    return x * y


@triton.jit
def _diff_prod_kernel(x1_ptr, x2_ptr, out_ptr, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    a = tl.load(x1_ptr + row * COLS + offs)
    b = tl.load(x2_ptr + row * COLS + offs)
    d = a - b
    prod_val = tl.reduce(d, 0, _mul)
    tl.store(out_ptr + row, prod_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        rows, cols = x1.shape
        out = torch.empty((rows,), dtype=torch.float32, device=x1.device)
        _diff_prod_kernel[(rows,)](x1, x2, out, cols, BLOCK_SIZE=cols)
        return out


def get_inputs():
    x1 = torch.randn(64, 128)
    x2 = torch.randn(64, 128)
    return [x1, x2]


def get_init_inputs():
    return []
