import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    # MiSH(x) = x * tanh(softplus(x)), softplus(x) = 0.5 * log(1 + exp(x))
    # tanh(sp) with sp = 0.5*log(1+exp(x)):  2*sp = log(1+exp(x))
    #   => exp(2*sp) = 1 + exp(x) =: t
    #   => tanh(sp) = (t - 2) / t
    t = tl.exp(x) + 1.0
    tanh_sp = (t - 2.0) * (1.0 / t)
    return x * tanh_sp


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, y_ptr,
                           nout,
                           BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * (2 * nout)
    obase = y_ptr + pid * nout

    offs = tl.arange(0, nout)
    a = tl.load(base + offs).to(tl.float32)
    b = tl.load(base + offs + nout).to(tl.float32)
    res = (_mish(a) + _mish(b)) * 0.5
    tl.store(obase + offs, res.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        nout = L // 2
        y = torch.empty((B, nout), device=x.device, dtype=x.dtype)
        _mish_avgpool1d_kernel[(B,)](x, y, nout)
        return y
