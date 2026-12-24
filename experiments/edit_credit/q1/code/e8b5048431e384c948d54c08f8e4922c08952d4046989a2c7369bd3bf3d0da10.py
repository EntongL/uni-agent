import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_softplus_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    xb = tl.load(X + pid * BLOCK)
    e = 1 - xb
    v = tl.minimum(e, 0.0) + tl.log(1.0 + tl.exp(e))
    tl.store(Out + pid * BLOCK, v)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.to(torch.float32)
        n = x.numel()
        BLOCK = 1024
        m = n // BLOCK
        grid = (m,)
        out = torch.empty((m,), dtype=torch.float32, device=x.device)
        _logical_not_softplus_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
