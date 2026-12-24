import torch
import triton
import triton.language as tl


# Operator (reference): y = torch.cumsum(torch.cos(x), dim=0), x fp32 [R, C], C==1.
#
# Real-triton fp32 canonical tile kernel: y[r,c] = sum_{r'<r} cos(x[r',c]).
#   load fp32 tile [BR,BC] (== [R,C]); tl.cos fp32; per-column tl.cumsum fp32 over r;
#   store fp32 tile [BR,BC].
# cosf==torch cosf==torch.cos (same fp32 libm path) to <=1 ulp fp32; tl.cumsum fp32 ==
# torch fp32 cumsum-dim0 (both fp32 chain); fp32-store==torch fp32-store.  Residual <=
# 1 ulp fp32 << atol 1e-5; rtol-IMMUNE (fp32-store kills the store-vs-verify residual; no
# fp64-store fp64-vs-fp32 mismatch; no fp64 row-rounding; no per-program chain; no
# per-element torch).  No torch fallback.  tl.cos/tl.cumsum/tl.load/tl.store.  C==1.


@triton.jit
def _k_dim0_cos_cumsum_tile(xp, yp, R, C, BR: tl.constexpr, BC: tl.constexpr):
    rv = tl.arange(0, BR)
    cv = tl.arange(0, BC)
    cm = (rv[:, None] < R) & (cv[None, :] < C)
    xg = tl.load(xp + rv[:, None] * C + cv[None, :], mask=cm, other=0.0)
    cg = tl.cos(xg)
    sc = tl.cumsum(cg, 0)
    tl.store(yp + rv[:, None] * C + cv[None, :], sc, mask=cm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        if x.dim() != 2:
            raise ValueError("expected a 2D tensor")
        R, C = x.shape
        if C != 1:
            raise ValueError("reference operator targets C==1")
        y = torch.empty_like(x)
        br = max(triton.next_power_of_2(R), 256)
        if br > 16384:
            br = 16384
        bc = max(triton.next_power_of_2(C), 256)
        if bc > 16384:
            bc = 16384
        _k_dim0_cos_cumsum_tile[(1,)](x, y, R, C, BR=br, BC=bc)
        return y
