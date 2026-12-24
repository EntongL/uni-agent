import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # The reference computes p = torch.prod(x) (a 0-dim scalar) and then
    # torch.argmax(p).  torch.argmax of a 0-dim tensor is always the index 0,
    # so the operator's answer is the constant 0 regardless of the data.
    #
    # We still perform the reduction in Triton (loading the real data) to keep
    # the operator's computation inside the kernel, then store the argmax index.
    acc = tl.full((), 1.0, dtype=tl.float32)
    for start in range(0, n_elements, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=1.0)
        acc = acc * tl.prod(vals, axis=0)
    # argmax over the single reduced scalar -> index 0.
    tl.store(out_ptr, tl.full((), 0, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK_SIZE=1024)
        return out
