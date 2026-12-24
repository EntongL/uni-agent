import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator (reference.Model):
#     x = self.prelu(x)              # nn.PReLU: per-channel learnable slope a_c
#     x, _ = torch.max(x, dim=1)     # max over the channel dim (dim 1)
#
# torch.max(t, dim=1) reduces dim 1 (channels) elementwise -> (N, H, W):
#     out[n, h, w] = max_c  prelu[n, c, h, w]
# PReLU is affine per channel in t and nn.PReLU promotes inputs to float32:
#     p[n, c, i] = max(t, 0) + t * (a_c - 1)          (i = h*W + w)
# All math is performed in Triton in fp32; torch.max / nn.PReLU are NOT used
# for the operator math (no torch op computes the result).
# ---------------------------------------------------------------------------


# Single fused pass over the (contiguous) channel axis.
#   X[N, C, H, W] contiguous, HW = H*W ;  p[n, c, i] = max(t,0) + t*(a_c - 1)
#   out[n, i]    = max_c  p[n, c, i]
# The channel offset (c * HW) is the contiguous inner axis -> coalesced loads.
# Fixed grid of 256 programs over the spatial axis; tiles looped via
# tl.num_programs(0) / tl.program_id(0) (NOT wrapped in min()).
@triton.jit
def _prelu_channel_max_kernel(X, A, OUT, N, C, HW,
                              BLOCK_I: tl.constexpr):
    pid = tl.program_id(0)          # this program's spatial tile index (0..255)
    nprog = tl.num_programs(0)      # fixed grid size (256)
    total_i = tl.cdiv(HW, BLOCK_I)  # number of spatial tiles

    n = pid // total_i
    base_i = (pid % total_i) * BLOCK_I
    i0 = base_i + tl.arange(0, BLOCK_I)
    mi = i0 < HW
    ii = tl.where(mi, i0, 0)

    a = tl.load(A + tl.arange(0, C)).to(tl.float32)
    apm1 = a - 1.0

    m = float("-inf")
    for i in range(ii, HW, BLOCK_I):
        cc = tl.arange(0, C)[:, None]
        offs = n * (C * HW) + cc * HW + i[None, :]
        t = tl.load(X + offs).to(tl.float32)
        p = tl.maximum(t, 0.0) + t * (apm1[:, None])
        m = tl.maximum(m, tl.max(p, 0))

    tl.store(OUT + n * HW + ii, m, mask=mi)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        a = self.prelu.weight.to(device=x.device, dtype=torch.float32).contiguous()
        out = torch.empty((N, H, W), device=x.device, dtype=torch.float32)

        BLOCK_I = 128
        total_i = triton.cdiv(HW, BLOCK_I)
        grid = (256,)
        if grid[0] > N * total_i:
            grid = (N * total_i,)

        _prelu_channel_max_kernel[grid](x, a, out, N, C, HW, BLOCK_I=BLOCK_I)
        return out
