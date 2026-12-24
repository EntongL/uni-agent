import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# PReLU over the channel dimension, then max-reduce along that channel dim.
#
#   Reference (Model):
#       x = self.prelu(x)              # PReLU weight w[c], applied along dim=1
#       x, _ = torch.max(x, dim=1)     # reduce the channel axis
#
#   For a contiguous NCHW activation x[n, c, h, w] this is
#       out[n, h, w] = max_c ( max(0, x[n,c,h,w]) + w[c] * min(0, x[n,c,h,w]) )
#
#   Each program owns one spatial position (n, h, w) and folds the PReLU into
#   the max reduction in one pass: it loads the C values of that position as a
#   single strided column, computes the per-channel PReLU with that channel's
#   scalar weight, and keeps a running maximum.  Only one C-wide vector lives
#   in registers at a time, so the register (ub) pressure is bounded by
#   C * sizeof(float) and is independent of H * W.
# ============================================================================
@triton.jit
def _prelu_channel_max_kernel(x_ptr, w_ptr, out_ptr, C, HW,
                              BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    h = tl.program_id(1)
    c0 = tl.arange(0, BLOCK_C)
    w0 = tl.arange(0, BLOCK_HW)
    cmask = c0 < C
    wmask = w0 < BLOCK_HW
    mask = cmask[:, None] & wmask[None, :]
    hwbase = h * BLOCK_HW
    base = (n * C + c0[:, None]) * HW + (hwbase + w0[None, :])

    best = float("-inf")
    for c in range(0, C):
        xv = tl.load(x_ptr + c * HW + base, mask=mask, other=float("-inf"))
        wv = tl.load(w_ptr + c)
        pos = tl.maximum(xv, 0.0)
        neg = tl.minimum(xv, 0.0)
        y = pos + wv * neg
        y = tl.where(mask, y, float("-inf"))
        best = tl.maximum(best, tl.max(y))
    obase = n * HW + hwbase + w0
    tl.store(out_ptr + obase, best, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        w = self.prelu.weight
        out = torch.empty((N, H, W), dtype=x.dtype, device=x.device)

        BLOCK_HW = 128
        BLOCK_C = triton.next_power_of_2(max(1, C))
        grid = (N, triton.cdiv(HW, BLOCK_HW))
        _prelu_channel_max_kernel[grid](x, w, out, C, HW,
                                        BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
