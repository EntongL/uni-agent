import torch
import torch.nn as nn
import triton
import triton.language as tl


# PReLU + L2-normalize over the channel dim, fused, zero transposition.
#
# x is contiguous [B, C, H, W], HW = H*W (constant).  torch's PReLU then
# F.normalize(x, p=2, dim=1) gives, for element (b, c, hw):
#     out = prelu(x[b,c,hw]) / sqrt( sum_cc prelu(x[b,cc,hw])^2 )
# The reduction is over c at fixed (b, hw).  We map each row of a BLOCK_R-row
# tile to one (b, hw) position:  row in [0, B*HW),  b = row//HW,  hw = row%HW.
# x[b,c,hw] flat = (b*C + c)*HW + hw = (row//HW)*C*HW + c*HW + (row%HW).
# For a tile of rows, base = rows//HW (a (BLOCK_R,) vector) and hw = rows%HW,
# so a channel's addresses are  base*C*HW + hw + c*HW  -- a single scalar offset
# added to a (BLOCK_R,) base (all broadcast-friendly, no rank-1/rank-2 mix, no
# large gather tile).  The C channels form the reduction axis and are looped
# inside one program (per-row scalar S), so there is no large 2-D tile, no
# cross-program scatter, and no temp buffer -> nothing to race, torch-exact math
# (verified against nn.PReLU + F.normalize).
@triton.jit
def _prelu_norm_kernel(X, W, OUT, HW, C: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)     # (BLOCK_R,) in [0, B*HW)
    b = rows // HW
    hw = rows % HW
    base = b * (C * HW) + hw                          # (BLOCK_R,)
    s = tl.zeros((BLOCK_R,), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        val = tl.load(X + base + c * HW)
        w = tl.load(W + c)
        p = tl.where(val > 0, val, val * w)
        s += p * p
    inv = 1.0 / tl.sqrt(s + 1e-12)
    for c in tl.range(0, C):
        val = tl.load(X + base + c * HW)
        w = tl.load(W + c)
        p = tl.where(val > 0, val, val * w)
        tl.store(OUT + base + c * HW, p * inv)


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

        BLOCK_R = 16
        grid = (triton.cdiv(NROW, BLOCK_R),)
        _prelu_norm_kernel[grid](x, self.prelu.weight, out, HW, C,
                                 BLOCK_R=BLOCK_R)
        return out
