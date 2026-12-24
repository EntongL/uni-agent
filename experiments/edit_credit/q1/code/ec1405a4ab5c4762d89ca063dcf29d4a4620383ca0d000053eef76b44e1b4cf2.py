import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_min_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    eq = (x == t1)
    result = tl.minimum(eq, t2)
    tl.store(out_ptr + offs, result, mask=mask)


def _launch(x, t1, t2, out):
    N = x.numel()
    BLOCK_SIZE = 1024
    NUM_PROGS = 256
    while NUM_PROGS * BLOCK_SIZE < N:
        NUM_PROGS *= 2
    grid = (NUM_PROGS,)
    _eq_min_kernel[grid](x, t1, t2, out, N, BLOCK_SIZE=BLOCK_SIZE)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x, dtype=x.dtype)
        _launch(x, self.tensor1, self.tensor2, out)
        return out
