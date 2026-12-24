import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(X, P, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    val = tl.math.tanh(x)
    p0 = tl.load(P + 0)
    p1 = tl.load(P + 1)
    p2 = tl.load(P + 2)
    p3 = tl.load(P + 3)
    p4 = tl.load(P + 4)
    val = val + p0 + p1 + p2 + p3 + p4
    tl.store(OUT + offs, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        orig_shape = x.shape
        x = x.reshape(-1)
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        pflat = torch.stack([p.reshape(()) for p in self.param_list]).contiguous()
        _tanh_add_kernel[(n // BLOCK_SIZE,)](x, pflat, out, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
