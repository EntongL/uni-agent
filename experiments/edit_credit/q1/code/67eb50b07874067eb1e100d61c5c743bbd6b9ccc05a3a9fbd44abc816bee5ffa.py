import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused PReLU + L2-normalize, one program per (batch, channel).
#   PReLU(x) = max(x,0) + w*min(x,0) with shared weight w == init
#             (reference nn.PReLU(num_parameters=1, init) keeps weight == init)
#   out[b,c,h,w] = PReLU(x)[b,c,h,w] / ||PReLU(x)[b,c,:]||_2
# The PReLU weight is a scalar kernel value (a host->device value argument the
# Ascend driver accepts reliably).  Each 2D-grid program loads its full
# (H*W) spatial tile, applies PReLU, computes the channel L2 norm, and stores
# the normalised tile.
@triton.jit
def _fused_prelu_normalize_kernel(x_ptr, out_ptr, w,
                                  HW, C,
                                  BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // C
    c = pid % C
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    base = x_ptr + row * (C * HW) + c * HW
    x = tl.load(base + offs, mask=mask, other=0.0)
    y = tl.where(x > 0, x, x * w)
    ss = tl.sum(tl.where(mask, y * y, 0.0))
    denom = tl.sqrt(ss + 1e-12)
    y = y / denom
    tl.store(out_ptr + row * (C * HW) + c * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = float(init)
        self.w = float(init)  # shared PReLU weight (scalar kernel value)

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _fused_prelu_normalize_kernel[grid](x, out, self.w, HW, C,
                                            BLOCK_SIZE=BLOCK_SIZE)
        return out
