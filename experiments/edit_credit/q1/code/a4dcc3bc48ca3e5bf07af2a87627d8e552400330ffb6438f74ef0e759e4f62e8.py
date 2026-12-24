import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.tanh(x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _add_scalar_kernel(a_ptr, s_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask)
    s = tl.load(s_ptr + 0)
    tl.store(out_ptr + offs, a + s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.contiguous().view(-1)
        N = x2.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        y = torch.empty_like(x2)
        _tanh_add_kernel[(grid,)](x2, y, N, BLOCK_SIZE=BLOCK_SIZE)

        # accumulate each scalar param (shape (1,)) broadcast over the tensor
        cur = y
        for param in self.param_list:
            nxt = torch.empty_like(cur)
            _add_scalar_kernel[(grid,)](cur, param, nxt, N, BLOCK_SIZE=BLOCK_SIZE)
            cur = nxt

        return cur.view(orig_shape)
