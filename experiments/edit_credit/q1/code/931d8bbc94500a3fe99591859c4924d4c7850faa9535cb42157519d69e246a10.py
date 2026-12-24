import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sigmoid_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask)
        sp = tl.log(1.0 + tl.exp(x))
        out = 1.0 / (1.0 + tl.exp(-sp))
        tl.store(Y + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        BLOCK = 1024
        grid = (256,)
        _softplus_sigmoid_kernel[grid](x, y, n, BLOCK=BLOCK)
        return y
