import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(x_ptr, mx_ptr, HW, C, BLOCK_HW: tl.constexpr):
    # x is a flat 1D [C * HW] buffer (HW contiguous, HW % BLOCK_HW == 0).
    # mx[c] = max over hw in [0, HW) of x[c * HW + hw]
    c = tl.program_id(0)
    base = x_ptr + c * HW
    m = tl.full([BLOCK_HW], float("-inf"), tl.float32)
    for hw0 in range(0, HW, BLOCK_HW):
        offs = hw0 + tl.arange(0, BLOCK_HW)
        x = tl.load(base + offs)
        m = tl.maximum(m, x)
    tl.store(mx_ptr + c, tl.max(m, 0))


@triton.jit
def _scale_mul_kernel(x_ptr, mx_ptr, out_ptr, HW, C, scale, BLOCK_HW: tl.constexpr):
    # out[c * HW + hw] = x[c * HW + hw] * scale * mx[c]
    c = tl.program_id(0)
    base = x_ptr + c * HW
    obase = out_ptr + c * HW
    mx = tl.load(mx_ptr + c)
    for hw0 in range(0, HW, BLOCK_HW):
        offs = hw0 + tl.arange(0, BLOCK_HW)
        x = tl.load(base + offs)
        res = x * scale * mx
        tl.store(obase + offs, res)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        dims = self.dims
        scaling = float(self.scaling_factor)

        C = int(x.shape[dims])
        HW = x.numel() // C
        HW = int(HW)

        BLOCK_HW = 1024
        mx = torch.empty(C, device=x.device, dtype=torch.float32)
        _max_reduce_kernel[(C,)](x, mx, HW, C, BLOCK_HW)

        out = torch.empty_like(x)
        _scale_mul_kernel[(C,)](x, mx, out, HW, C, scaling, BLOCK_HW)

        # DIAGNOSTIC: global max magnitude of x (independent of mx path).
        mxg = torch.empty(1, device=x.device, dtype=torch.float32)
        _max_reduce_kernel[(1,)](x, mxg, HW * C, 1, BLOCK_HW)

        return [out, mxg]
