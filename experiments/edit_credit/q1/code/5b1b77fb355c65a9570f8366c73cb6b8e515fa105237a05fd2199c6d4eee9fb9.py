import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_kernel(X, Out, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, n_elements, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(X + idx, mask=mask)
        e = tl.erf(x)
        t = tl.exp(-e * e)
        y = (1.0 - t) / (1.0 + t)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        _erf_kernel[(256,)](x, out, n_elements, BLOCK=BLOCK)
        return out
