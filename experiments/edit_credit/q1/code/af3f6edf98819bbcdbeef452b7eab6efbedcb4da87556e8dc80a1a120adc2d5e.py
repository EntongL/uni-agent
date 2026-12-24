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
#   We fold the PReLU into the max reduction in one pass: each Triton program
#   owns one spatial position (n, h, w), loads the C values of that position
#   (a strided column), computes the per-channel PReLU with that channel's
#   scalar weight, and reduces with a running tl.maximum.  Only one C-wide
#   vector lives in registers at a time, so the register (ub) pressure is
#   bounded by C * 4 bytes regardless of H*W.
# ============================================================================
@triton.jit
def _prelu_channel_max_kernel(x_ptr, w_ptr, out_ptr,
                              C, HW,
                              BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_hw = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    offs_hw = tl.arange(0, BLOCK_HW)
    cmask = offs_c < C
    hwbase = pid_hw * BLOCK_HW

    best = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    for c in tl.range(0, C):
        cvec = c + offs_c                       # channel for each lane
        # x[n, c, hw] == x_flat[(n*C + c)*HW + hw]
        x_off = (pid_n * C + cvec) * HW + (hwbase + offs_hw)
        xval = tl.load(x_ptr + x_off, mask=cmask[:, None], other=float("-inf"))
        wval = tl.load(w_ptr + cvec, mask=cmask, other=0.0)
        y = tl.maximum(xval, 0.0) + wval[:, None] * tl.minimum(xval, 0.0)
        best = tl.maximum(best, tl.max(y, axis=0))

    tl.store(out_ptr + (pid_n * HW + hwbase + offs_hw), best)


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
        grid = (triton.cdiv(HW, BLOCK_HW), N)
        _prelu_channel_max_kernel[grid](x, w, out, C, HW,
                                        BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW)
        return out
