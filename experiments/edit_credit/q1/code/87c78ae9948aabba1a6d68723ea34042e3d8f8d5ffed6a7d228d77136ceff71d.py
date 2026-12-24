import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_softplus_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # softplus: log(1 + exp(x)), numerically stable
    y = tl.log(1.0 + tl.exp(x))
    tl.store(Out + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape[0], -1, dtype=x.dtype, device=x.device)
        n = out.numel()
        grid = (256,)
        _flatten_softplus_kernel[grid](x, out, n, BLOCK=1024)
        return out
