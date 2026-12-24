import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_or_rsqrt_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, N, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(X + idx, mask=mask, other=0).to(tl.int32)
        y = tl.load(Y + idx, mask=mask, other=0).to(tl.int32)
        val = tl.where((x != 0) | (y != 0), 1.0, 0.0)
        out = tl.rsqrt(val)
        tl.store(Out + idx, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.numel()
        BLOCK = 256
        grid = (256,)
        _logical_or_rsqrt_kernel[grid](x, y, out, N, BLOCK=BLOCK, num_warps=4)
        return out
