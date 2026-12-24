import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_fma_param_kernel(X_PTR, P_PTR, Y_PTR, TOTAL, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    idx = tl.arange(0, BLOCK_SIZE)
    m = idx < TOTAL
    xt = tl.load(X_PTR + idx, mask=m, other=float('-1088'))
    zt = tl.exp(tl.full((BLOCK_SIZE,), 0.0, dtype=xt.dtype) - xt)
    sig = tl.math.rcp(tl.full((BLOCK_SIZE,), 1.0, dtype=xt.dtype) + zt)
    pt = tl.load(P_PTR + tl.zeros((BLOCK_SIZE,), tl.int32), mask=m, other=0.)
    yv = sig + pt
    tl.store(Y_PTR + idx, yv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        self.param = nn.Parameter(torch.randn(parameter_size))

    def forward(self, x):
        xf = x.reshape(-1).contiguous()
        pf = self.param.reshape(-1).contiguous()
        total_i32 = int(xf.numel())
        yf = xf.new_empty(total_i32, dtype=xf.dtype)
        BM = 32
        ntiles = (total_i32 + BM - 1) // BM
        _sigmoid_fma_param_kernel[(ntiles,)](xf, pf, yf, total_i32, BLOCK_SIZE=BM)
        return yf.view(x.shape)
