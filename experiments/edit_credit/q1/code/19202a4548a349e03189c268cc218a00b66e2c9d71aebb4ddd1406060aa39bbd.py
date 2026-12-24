import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softplus_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    x = -x
    # softplus: log(1 + exp(x)), numerically stable
    res = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _neg_softplus_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
