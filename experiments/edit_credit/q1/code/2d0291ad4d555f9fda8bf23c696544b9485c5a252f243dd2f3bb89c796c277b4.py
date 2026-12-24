import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_reduce_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    acc = tl.prod(x, axis=0)
    tl.store(out_ptr, acc)


@triton.jit
def _scalar_argmax_kernel(out_ptr):
    # torch.argmax of a 0-d tensor is defined to be 0.
    tl.store(out_ptr, 0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        x32 = x.view(torch.float32)
        out = torch.empty((), device=x.device, dtype=torch.float32)
        if N > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(N, BLOCK_SIZE),)
            _prod_reduce_kernel[grid](x32, out, N, BLOCK_SIZE=BLOCK_SIZE)
        res = torch.empty((), device=x.device, dtype=torch.int64)
        _scalar_argmax_kernel[(1,)](res)
        return res
