import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU + L2-normalize over the channel dim, one fused pass, zero transposition.
#
# x is contiguous [B, C, H, W] with HW = H*W (constant per input).  torch's
# PReLU then F.normalize(x, p=2, dim=1) produces, for element (b, c, hw):
#     out = prelu(x[b,c,hw]) / sqrt( sum_cc prelu(x[b,cc,hw])^2 )
# i.e. the reduction runs along c at fixed (b, hw).  We index that element
# directly in x's native contiguous layout with a 2-D block: row i is one (b, hw)
# position, col c is the channel.  x[b,c,hw] flat = (b*C + c)*HW + hw.  With
# row = pid*BLOCK_N + i in [0, B*HW), b = row//HW, hw = row%HW, the address is
#     (b*C + c)*HW + hw = (row - hw)*C + c*HW + hw = (row - row%HW)*C + c*HW + row%HW
# which we compute in-kernel as (rows - hw)*C + cs*HW + hw.  The reduction is a
# per-row sum over the channel axis; the write lands back on the same address.
# No cross-program scatter, no shared temp buffer -> nothing to race.
@triton.jit
def _prelu_norm_kernel(X, W, OUT, HW, C: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)   # i in [0, B*HW)
    hw = rows % HW
    b = rows // HW
    cs = tl.arange(0, BLOCK_C)
    x_addr = (b * C + cs[None, :]) * HW + hw[:, None]   # (BLOCK_N, BLOCK_C)
    x = tl.load(X + x_addr)
    w = tl.load(W + cs)                            # (BLOCK_C,)
    p = tl.where(x > 0, x, x * w[None, :])         # (BLOCK_N, BLOCK_C)
    s = tl.sum(p * p, axis=1)                      # (BLOCK_N,)
    inv = 1.0 / tl.sqrt(s + 1e-12)                 # (BLOCK_N,)
    tl.store(OUT + x_addr, p * inv[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        NROW = B * HW

        out = torch.empty_like(x)

        BLOCK_C = max(16, triton.next_power_of_2(C))
        BLOCK_N = 128
        grid = (triton.cdiv(NROW, BLOCK_N),)
        _prelu_norm_kernel[grid](x, self.prelu.weight, out, HW, C,
                                 BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C)
        return out
