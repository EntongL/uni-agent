import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_erf_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = N
    step = nprog * BLOCK
    for i in range(pid * BLOCK, total, step):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < total
        x = tl.load(X + offs, mask=mask)
        y = tl.maximum(tl.erf(x), 0)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 4096
        grid = (256,)
        _relu_erf_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
