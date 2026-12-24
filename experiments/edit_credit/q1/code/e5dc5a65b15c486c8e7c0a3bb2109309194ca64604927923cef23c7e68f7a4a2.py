import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softplus_prod_kernel(X, Out, NCOLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < NCOLS
    x = tl.load(X + row * NCOLS + offs, mask=mask, other=0)
    sp = tl.log(1 + tl.exp(x))
    # product = exp(sum(log(sp)))
    result = tl.exp(tl.sum(tl.log(sp)))
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape[0], 1, device=x.device, dtype=x.dtype)
        ncol = x.shape[1]
        BLOCK = triton.next_power_of_2(ncol)
        _softplus_prod_kernel[(x.shape[0],)](x, out, ncol, BLOCK=BLOCK)
        return out
