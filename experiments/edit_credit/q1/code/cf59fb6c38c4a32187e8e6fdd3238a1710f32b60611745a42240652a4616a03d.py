import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_bias_kernel(X, B, OUT, N, S, BLOCK_SIZE: tl.constexpr, NPARAM: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    bptrs = B + tl.arange(0, NPARAM)
    acc = tl.load(bptrs)
    acc = tl.sum(acc)
    offs0 = pid * BLOCK_SIZE
    for base in tl.range(offs0, N, nprog * BLOCK_SIZE):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        xv = tl.load(X + offs, mask=mask)
        xv = xv.to(tl.float32)
        ex = tl.exp(-2.0 * xv)
        y = (1.0 - ex) / (1.0 + ex)
        tl.store(OUT + offs, y + acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.param_list = nn.ParameterList([nn.Parameter(torch.randn(1)) for _ in range(5)])

    def forward(self, x):
        xp = x.contiguous()
        out = xp.clone()
        N = xp.numel()
        S = xp.stride()[0] if x.dim() > 1 else 1
        dev = xp.device
        B = self.param_list[0].new_tensor([p.reshape(()).item() for p in self.param_list]).to(dev)
        BLOCK_SIZE = 1024
        _tanh_bias_kernel[(256, 1)](xp, B, out, N, S, BLOCK_SIZE=BLOCK_SIZE, NPARAM=B.numel(), num_warps=1, num_stages=2)
        return out
