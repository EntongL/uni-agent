import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _tanh_flat_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # single flat tensor: plain contiguous load, tanh in fp32, contiguous store
    val = tl.load(X + offs)
    val = libdevice.tanh(val.to(tl.float32)).to(Y.dtype.element_ty)
    tl.store(Y + offs, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        # torch.roll is a pure memory permutation; express it as a flat
        # contiguous gather index so the kernel stays a single flat tensor.
        idx = torch.roll(x, shifts=(1, 2), dims=(2, 3)).reshape(-1)
        x = idx.to(torch.int64)
        y = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        _tanh_flat_kernel[(total // BLOCK_SIZE,)](x, y, total, BLOCK_SIZE=BLOCK_SIZE)
        return y.view(x.shape)
