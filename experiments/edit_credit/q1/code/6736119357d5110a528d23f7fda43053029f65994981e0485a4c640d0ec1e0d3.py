import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_add_kernel(X, P, OUT, total, BLOCK_SIZE: tl.constexpr):
    total_blocks = tl.cdiv(total, BLOCK_SIZE)
    pid = tl.program_id(0)
    for block_idx in range(pid, total_blocks, tl.num_programs(0)):
        offs = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + offs).to(tl.float32)
        e2 = tl.exp(-2.0 * x)
        tanh_x = (1.0 - e2) / (1.0 + e2)
        acc = tanh_x
        acc += tl.load(P + 0).to(tl.float32)
        acc += tl.load(P + 1).to(tl.float32)
        acc += tl.load(P + 2).to(tl.float32)
        acc += tl.load(P + 3).to(tl.float32)
        acc += tl.load(P + 4).to(tl.float32)
        tl.store(OUT + offs, acc.to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        out = torch.empty_like(x)
        total = x.numel()
        pbuf = torch.stack([p.reshape(()) for p in self.param_list]).contiguous()
        BLOCK_SIZE = 256
        NPROG = 256
        grid = (NPROG,)
        _tanh_add_kernel[grid](x, pbuf, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
