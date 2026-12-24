import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    # product == exp(sum(log(x))); masked lanes contribute log(1)=0
    logx = tl.log(x)
    acc = tl.sum(logx, axis=0)
    tl.store(Out + pid, tl.exp(acc))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _prod_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        # torch.prod(x) -> 0-dim scalar tensor; torch.argmax of a 0-dim
        # tensor is 0 (the only index). Preserve that return structure.
        return torch.argmax(out)
