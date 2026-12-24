import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_max_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    v = tl.log(x + 1)
    local_max = tl.max(v)
    tl.atomic_max(Out, local_max)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.full((1,), float('-inf'), dtype=torch.float32, device=x.device)
        block = 1024
        grid = ((n + block - 1) // block,)
        _log1p_max_kernel[grid](x, out, n, BLOCK=block)
        return out
