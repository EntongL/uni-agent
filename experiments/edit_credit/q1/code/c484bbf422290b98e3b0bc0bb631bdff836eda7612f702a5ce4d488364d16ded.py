import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diff_prod_kernel(x1_ptr, x2_ptr, out_ptr, COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    base1 = x1_ptr + row * COLS
    base2 = x2_ptr + row * COLS
    d = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for c in range(0, COLS, BLOCK_SIZE):
        a = tl.load(base1 + c + offs)
        b = tl.load(base2 + c + offs)
        d = d * (a - b)
    tl.store(out_ptr + row, tl.sum(d, 0))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        rows, cols = x1.shape
        out = torch.empty((rows,), dtype=torch.float32, device=x1.device)
        BLOCK_SIZE = 128
        _diff_prod_kernel[(rows,)](x1, x2, out, cols, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x1 = torch.randn(64, 128)
    x2 = torch.randn(64, 128)
    return [x1, x2]


def get_init_inputs():
    return []
