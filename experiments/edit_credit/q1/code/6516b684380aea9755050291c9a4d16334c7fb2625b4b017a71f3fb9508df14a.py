import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(X, P, OUT, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)
    acc = tl.tanh(x)
    acc += tl.load(P + 0)
    acc += tl.load(P + 1)
    acc += tl.load(P + 2)
    acc += tl.load(P + 3)
    acc += tl.load(P + 4)
    tl.store(OUT + offs, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        pbuf = torch.stack([p.reshape(()) for p in self.param_list]).contiguous()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tanh_add_kernel[grid](x, pbuf, out, BLOCK_SIZE=BLOCK_SIZE)
        return out
