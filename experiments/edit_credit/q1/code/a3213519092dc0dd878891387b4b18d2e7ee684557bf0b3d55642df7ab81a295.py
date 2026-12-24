import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(x_ptr, alpha_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    a = tl.load(alpha_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x >= 0, x, a * x)
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _cosine_kernel(y_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    num_blocks = tl.cdiv(total, BLOCK_SIZE)
    pid = tl.program_id(0)
    dot = tl.zeros((), dtype=tl.float32)
    for i in range(pid, num_blocks, tl.num_programs(0)):
        offs = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(y * y)
    res = 1.0 / tl.sqrt(dot)
    tl.store(out_ptr, res)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, alpha_init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters, init=alpha_init)

    def forward(self, x):
        alpha = self.prelu.weight
        total = x.numel()
        y = torch.empty_like(x)
        _prelu_kernel[(triton.cdiv(total, 1024),)](x, alpha, y, total, BLOCK_SIZE=1024)
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _cosine_kernel[(1,)](y, out, total, BLOCK_SIZE=1024)
        return out
