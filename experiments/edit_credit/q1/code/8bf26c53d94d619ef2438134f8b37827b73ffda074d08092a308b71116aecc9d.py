import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(x_ptr, y_ptr, nout, BLOCK_N: tl.constexpr):
    # Per row: out[o] = 0.5 * ( mish(2o) + mish(2o+1) )
    # mish(x) = x * (exp(x) - 1) / (exp(x) + 1)
    row = tl.program_id(0)
    xrow = x_ptr + row * (2 * nout)
    yrow = y_ptr + row * nout
    for o in tl.static_range(nout):
        a = tl.load(xrow + 2 * o).to(tl.float32)
        b = tl.load(xrow + 2 * o + 1).to(tl.float32)
        ea = tl.exp(a)
        eb = tl.exp(b)
        ma = a * (ea - 1.0) * (1.0 / (ea + 1.0))
        mb = b * (eb - 1.0) * (1.0 / (eb + 1.0))
        tl.store(yrow + o, ((ma + mb) * 0.5).to(y_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, L = x.shape
        nout = L // 2
        y = torch.empty((B, nout), device=x.device, dtype=x.dtype)
        _mish_avgpool1d_kernel[(B,)](x, y, nout, BLOCK_N=512)
        return y
