import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish(x):
    # MiSH(x) = x * tanh(softplus(x)) = x * tanh(0.5 * log(1 + exp(x)))
    # Per-element softplus via exp to match torch semantics.
    e = tl.exp(x)
    sp = 0.5 * tl.log(1.0 + e)
    return x * tl.tanh(sp)


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, y_ptr,
                           L, nout,
                           BLOCK_L: tl.constexpr):
    pid = tl.program_id(0)
    base = x_ptr + pid * L
    obase = y_ptr + pid * nout

    acc = tl.zeros((BLOCK_L,), tl.float32)
    for k in tl.static_range(2):
        offs = k * (BLOCK_L // 2) + tl.arange(0, BLOCK_L // 2)
        vals = tl.load(base + offs).to(tl.float32)
        acc += _mish(vals)

    res = acc * 0.5
    ooffs = tl.arange(0, nout)
    tl.store(obase + ooffs, res.to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        nout = L // 2
        y = torch.empty((B, nout), device=x.device, dtype=x.dtype)
        BLOCK_L = max(16, triton.next_power_of_2(nout))
        _mish_avgpool1d_kernel[(B,)](x, y, L, nout, BLOCK_L=BLOCK_L)
        return y
