import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_sigmoid_kernel(x_ptr, out_ptr, n_batch, n_inner, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    inner_offs = tl.arange(0, BLOCK_SIZE)
    b = pid
    row = n_batch - 1 - b
    src_base = x_ptr + row * n_inner + inner_offs
    dst_base = out_ptr + b * n_inner + inner_offs
    x = tl.load(src_base)
    y = tl.sigmoid(x)
    tl.store(dst_base, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        n_batch = shape[0]
        n_inner = x.numel() // n_batch
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_inner)
        _flip_sigmoid_kernel[(n_batch,)](x, out, n_batch, n_inner, BLOCK_SIZE=BLOCK_SIZE)
        return out
