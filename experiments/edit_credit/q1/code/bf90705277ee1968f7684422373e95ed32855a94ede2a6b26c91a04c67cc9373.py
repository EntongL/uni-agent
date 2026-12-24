import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Max reduction over the channel axis of a contiguous NCHW activation.
#
#   out[n, h, w] = max_c x[n, c, h, w]
#
#   Program (n, h) owns the contiguous row x[n, :, h, :] == x_flat
#   [(n*C+c)*HW + (h*W + w)] (c fastest, contiguous HW tile) and reduces it
#   over the C axis.  Only one HW-wide tile lives in registers at a time.
# ============================================================================
@triton.jit
def _channel_max_kernel(x_ptr, out_ptr, C, HW, W,
                        BLOCK_C: tl.constexpr, BLOCK_W: tl.constexpr):
    n = tl.program_id(0)
    h = tl.program_id(1)
    c0 = tl.arange(0, BLOCK_C)
    w0 = tl.arange(0, BLOCK_W)
    cmask = c0 < C
    wmask = w0 < BLOCK_W
    mask = cmask[:, None] & wmask[None, :]
    base = (n * C + c0[:, None]) * HW + (h * W + w0[None, :])
    xv = tl.load(x_ptr + base, mask=mask, other=float("-inf"))
    best = tl.max(xv, axis=0)
    obase = (n * HW + h * W) + w0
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
        out = torch.empty((N, H, W), dtype=x.dtype, device=x.device)
        BLOCK_W = 128
        BLOCK_C = triton.next_power_of_2(max(1, C))
        grid = (N, H)
        _channel_max_kernel[grid](x, out, C, HW, W,
                                  BLOCK_C=BLOCK_C, BLOCK_W=BLOCK_W)
        return out
