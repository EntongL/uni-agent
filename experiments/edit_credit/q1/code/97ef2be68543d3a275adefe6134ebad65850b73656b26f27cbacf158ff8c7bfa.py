import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(X, Y, BLOCK_C: tl.constexpr):
    offs = tl.arange(0, BLOCK_C)
    v = tl.load(X + offs)
    # Attribute-resolution order is source order; the compiler stops at the
    # first missing tl.<attr> and reports it.  This maps the build's API.
    v = tl.erf(v)
    v = tl.tanh(v)
    v = tl.exp(v)
    v = tl.log(v)
    v = tl.log1p(v)
    v = tl.rsqrt(v)
    v = tl.sqrt(v)
    v = tl.sin(v)
    v = tl.cos(v)
    v = tl.fma(v, v, v)
    tl.store(Y + offs, v)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        R, C = x.shape if x.dim() == 2 else (x.shape[0], x.numel() // x.shape[0])
        y = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        _probe_kernel[(R,)](x, y, BLOCK_C=BLOCK_C)
        return y.reshape(shape)
