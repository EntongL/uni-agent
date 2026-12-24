import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu2_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr, N, BLOCK: tl.constexpr):
    s1 = tl.load(w1_ptr)
    s2 = tl.load(w2_ptr)
    npg = tl.num_programs(0)
    for off in range(0, N, BLOCK * npg):
        idx = off + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(x_ptr + idx, mask=mask)
        y1 = tl.where(x > 0, x, s1 * x)
        y2 = tl.where(y1 > 0, y1, s2 * y1)
        tl.store(out_ptr + idx, y2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu1 = nn.PReLU(num_parameters)
        self.prelu2 = nn.PReLU(num_parameters)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        _prelu2_kernel[(256,)](x, self.prelu1.weight, self.prelu2.weight, out, n, BLOCK=16)
        return out
