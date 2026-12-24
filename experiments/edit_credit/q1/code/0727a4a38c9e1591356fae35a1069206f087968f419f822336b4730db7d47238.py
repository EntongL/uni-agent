import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_logical_and_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, N, num * BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.load(Y + offs, mask=mask, other=0.0)
        x = tl.minimum(tl.maximum(x, 0.0), 6.0)
        a = (x != 0.0).to(tl.int8)
        b = (y != 0.0).to(tl.int8)
        result = (a * b).to(Out.dtype.element_ty)
        tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 1024
        _relu6_logical_and_kernel[(256,)](x, y, out, n, BLOCK=block)
        return out
