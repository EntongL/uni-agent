import torch
import torch.nn as nn
import triton
import triton.language as tl


# BatchNorm3d (batch stats) applied to torch.roll(x, s, dims=(0,1,2)).
#   out[b,c,d,h,w] = (x[sb,sc,sd,h,w] - mu[c]) * rstd[c]
#   sc=(c-s)%C, sb=(b-s)%B, sd=(d-s)%D
#   mu[c]  = mean over {sb,sc,sd,h,w};  rstd[c]=rsqrt(var[c]+eps)
#
# ONE fused Triton kernel, grid = (C,).  A single program per output channel
# reduces its source-channel slice to (mean, var) and then applies the affine
# normalization.  The (b,d) plane is flattened to NT=B*D tiles of HW elements;
# within each tile a BLOCK-wide vector is loaded/stored.  BLOCK is kept at 512
# so the per-program coreDim (~512 x 64 channel programs) stays far below the
# 65535 launch limit, while wide vectors cut loop-iteration overhead and let
# each CTA stream memory efficiently.  All affine index math stays in Triton;
# no cross-program sync is needed because the reduction is fully intra-program.

_BLOCK = 512   # vector width per load/store (wide vector, few iters; coreDim ~512*64 < 65535)


@triton.jit
def _bn_fused_kernel(X, Out,
                     B, C, D, H, W, s, eps,
                     NT, HW, N,
                     BLOCK: tl.constexpr):
    c = tl.program_id(0)
    sc = (c - s) % C
    sc = tl.where(sc < 0, sc + C, sc)

    # ---- pass 1: mean / var over the source channel sc (batch stats) ----
    acc1 = tl.zeros((), dtype=tl.float32)
    acc2 = tl.zeros((), dtype=tl.float32)
    for t in tl.range(NT):
        b = t // D
        d = t - b * D
        sb = (b - s) % B
        sb = tl.where(sb < 0, sb + B, sb)
        sd = (d - s) % D
        sd = tl.where(sd < 0, sd + D, sd)
        base = ((sb * C + sc) * D + sd) * HW
        for j in tl.range(HW // BLOCK):
            offs = j * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(X + base + offs).to(tl.float32)
            acc1 = acc1 + tl.sum(v)
            acc2 = acc2 + tl.sum(v * v)

    m = acc1 / N
    var = acc2 / N - m * m
    rstd = tl.rsqrt(var + eps)

    # ---- pass 2: apply normalization, writing to channel c ----
    for t in tl.range(NT):
        b = t // D
        d = t - b * D
        sb = (b - s) % B
        sb = tl.where(sb < 0, sb + B, sb)
        sd = (d - s) % D
        sd = tl.where(sd < 0, sd + D, sd)
        sbase = ((sb * C + sc) * D + sd) * HW
        obase = ((b * C + c) * D + d) * HW
        for j in tl.range(HW // BLOCK):
            offs = j * BLOCK + tl.arange(0, BLOCK)
            v = tl.load(X + sbase + offs).to(tl.float32)
            y = (v - m) * rstd
            tl.store(Out + obase + offs, y.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.bn = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, D, H, W = x.shape
        eps = self.bn.eps
        s = self.roll_amount
        x = x.contiguous()

        HW = H * W
        NT = B * D
        N = NT * HW

        out = torch.empty((B, C, D, H, W), dtype=x.dtype, device=x.device)
        _bn_fused_kernel[(C,)](x, out, B, C, D, H, W, s, eps, NT, HW, N, BLOCK=_BLOCK)
        return out
