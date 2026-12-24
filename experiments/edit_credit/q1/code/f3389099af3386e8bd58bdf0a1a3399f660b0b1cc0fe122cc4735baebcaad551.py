import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    # mish(x) = x * tanh(softplus(x)); softplus(x)=log(1+exp(x))
    # tanh(sp) = (exp(2sp)-1)/(exp(2sp)+1); exp(2sp) = (1+exp(x))^2
    ex = tl.exp(x)
    t = 1.0 + ex
    e2 = t * t
    tanh_sp = (e2 - 1.0) / (e2 + 1.0)
    return x * tanh_sp


@triton.jit
def _mish_avg_pool1d_kernel(x_ptr, out_ptr, S, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    p = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    # output col within row j = p*BLOCK + cols
    j = p * BLOCK + cols
    a = tl.load(x_ptr + b * S + 2 * j)
    b_ = tl.load(x_ptr + b * S + 2 * j + 1)
    ma = _mish(a)
    mb = _mish(b_)
    out = (ma + mb) * 0.5
    tl.store(out_ptr + b * (S // 2) + j, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, S = x.shape
        out = torch.empty((B, S // 2), device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (B, (S // 2) // BLOCK)
        _mish_avg_pool1d_kernel[grid](x, out, S, BLOCK=BLOCK)
        return out
