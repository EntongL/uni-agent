import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(X, p0, p1, p2, p3, p4, OUT, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for i in range(pid, total, step):
        offs = i + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + offs).to(tl.float32)
        e2 = tl.exp(-2.0 * x)
        tanh_x = (1.0 - e2) / (1.0 + e2)
        acc = tanh_x
        acc += tl.load(p0).to(tl.float32)
        acc += tl.load(p1).to(tl.float32)
        acc += tl.load(p2).to(tl.float32)
        acc += tl.load(p3).to(tl.float32)
        acc += tl.load(p4).to(tl.float32)
        tl.store(OUT + offs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        pl = self.param_list
        BLOCK_SIZE = 256
        NPROG = 256
        grid = (NPROG,)
        _tanh_add_kernel[grid](x, pl[0], pl[1], pl[2], pl[3], pl[4], out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
