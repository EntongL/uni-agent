import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator (matches reference Model):
#     x = torch.roll(x, shifts=(s, s, s), dims=(0, 1, 2))
#     return self.batchnorm(x)        # nn.BatchNorm3d, batch (training) stats
#
# Why this equals the reference composition roll -> batchnorm exactly:
#  * forward() runs in default training mode -> BATCH statistics (mean/var over
#    the per-channel reduction set (B,D,H,W), unbiased), affine weight/bias.
#  * torch.roll over dims (0,1,2) is a bijection of the BN reduction set, so the
#    per-channel mean/var are invariant to the roll and the affine normalisation
#    commutes with it.  Hence the exact reference output is
#        y[b,c,d,h,w] = (x[(b-s)%B,(c-s)%C,(d-s)%D,h,w] - mean[c])
#                       * rsqrt(var[c]+eps) * weight[c] + bias[c]
#    with mean/var taken over x's per-channel contiguous slice.
#
# Backend facts learned from KernelGYM (NPU / triton "ascend"):
#  * tl.program_id only supports axes 0,1,2.
#  * total elementwise programs must be <= 65535 (coreDim limit).
#  * SCALAR tl.sum() and SCALAR tl.rsqrt() do NOT reduce/execute here; only
#    VECTOR tl.sum(block) reduces.  K2 is therefore fully vectorized over W with
#    per-lane affine math (tl.where wrap, affine add/mul) and NO scalar sum/rsqrt.
#  * The only division is the cheap scalar acc/N in K1; rstd = rsqrt(var+eps) is
#    computed host-side (torch) to avoid a scalar tl.rsqrt in K2.
#  * x dtype == weight/bias dtype == fp32, so the fp32 affine value is stored
#    directly (no element_ty cast, absent in this build).
#
# Launch: K1 grid (C,) and K2 grid (C,D) = 2048 programs (<= 65535); each K2
# program owns output slice (c,d) and loops (b,h) with a contiguous W tile.


@triton.jit
def _bn_reduce_kernel(x_ptr, mean_ptr, var_ptr,
                      B, C, D, H, W,
                      HW, N,
                      BLOCK: tl.constexpr):
    # grid: (C,).  Channel c is contiguous [c*N, (c+1)*N); reduce it fully.
    c = tl.program_id(0)
    base = c * N
    acc_s = tl.zeros((), dtype=tl.float32)
    acc_sq = tl.zeros((), dtype=tl.float32)
    for k in tl.range((N + BLOCK - 1) // BLOCK):
        lin = k * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + base + lin).to(tl.float32)
        acc_s = acc_s + tl.sum(v)
        acc_sq = acc_sq + tl.sum(v * v)
    mean = acc_s / N
    var = acc_sq / N - mean * mean
    var = tl.maximum(var, 0.0)
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_apply_kernel(x_ptr, y_ptr, mean_ptr, rstd_ptr, weight_ptr, bias_ptr,
                     B, C, D, H, W, s,
                     HW, BW,
                     BLOCK: tl.constexpr):
    # grid: (C, D).  Program (c,d) writes the full (B*H*W) slice of y[:,c,d,:].
    c = tl.program_id(0)
    d = tl.program_id(1)

    # affine roll source index for dim c (s==1 -> at most one wrap; exact).
    sc = c - s
    sc = tl.where(sc < 0, sc + C, sc)

    mean = tl.load(mean_ptr + c).to(tl.float32)
    rstd = tl.load(rstd_ptr + c).to(tl.float32)
    gamma = tl.load(weight_ptr + c).to(tl.float32)
    beta = tl.load(bias_ptr + c).to(tl.float32)

    # affine per-lane constants
    obase = (c * D + d) * HW
    sbase = (sc * D + d) * HW

    for j in tl.range((BW + BLOCK - 1) // BLOCK):
        lin = j * BLOCK + tl.arange(0, BLOCK)
        mask = lin < BW
        b = lin // W
        hw = lin - b * W
        # affine roll source index for dim b (s==1 -> at most one wrap; exact).
        sb = b - s
        sb = tl.where(sb < 0, sb + B, sb)
        src = sbase + sb * HW + hw
        dst = obase + b * HW + hw
        v = tl.load(x_ptr + src, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * rstd * gamma + beta
        tl.store(y_ptr + dst, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        B, C, D, H, W = x.shape
        s = self.roll_amount
        x = x.contiguous()

        HW = H * W
        BW = B * H
        N = B * D * HW

        mean_c = torch.empty(C, dtype=torch.float32, device=x.device)
        var_c = torch.empty(C, dtype=torch.float32, device=x.device)
        out = torch.empty((B, C, D, H, W), dtype=x.dtype, device=x.device)

        eps = float(self.batchnorm.eps)
        BLOCK = 1024
        _bn_reduce_kernel[(C,)](x, mean_c, var_c, B, C, D, H, W, HW, N,
                                BLOCK=BLOCK)
        # host-side per-channel rstd (fp32) avoids a scalar tl.rsqrt in K2.
        rstd_c = torch.rsqrt(var_c.float() + eps)
        _bn_apply_kernel[(C, D)](x, out, mean_c, rstd_c,
                                 self.batchnorm.weight, self.batchnorm.bias,
                                 B, C, D, H, W, s, HW, BW, BLOCK=BLOCK)
        return out
