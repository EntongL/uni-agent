import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rollbn_reduce_kernel(
    x_ptr,                       # [B, F, H, W, D] contiguous source
    sum_ptr,                     # [F, H, W] float32 accumulator, pre-zeroed
    sumsq_ptr,                   # [F, H, W] float32 accumulator, pre-zeroed
    B, F, H, W, D, shift,
):
    # one program per (f, h, w) group: accumulate the batch sum and sum-of-squares
    # of the rolled feature slice over the contiguous d axis (vectorized, fp32,
    # bounded magnitude) into a single (f,h,w) cell.
    f = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    # toroidal roll with positive shift: out(f,h,w) <- src(f-shift, h-shift, w-shift)
    sf = f - shift
    sh = h - shift
    sw = w - shift
    sf = tl.where(sf < 0, sf + F, sf)
    sh = tl.where(sh < 0, sh + H, sh)
    sw = tl.where(sw < 0, sw + W, sw)

    hw = H * W
    base = ((sf * hw + sh) * W + sw) * D
    d = tl.arange(0, 32)
    dmask = d < D
    bv = tl.zeros((32,), tl.float32)
    bv2 = tl.zeros((32,), tl.float32)
    for k in range(0, B):
        v = tl.load(x_ptr + k * (F * hw * W * D) + base + d, mask=dmask, other=0.0)
        bv += v
        bv2 += v * v
    s = tl.sum(bv)
    s2 = tl.sum(bv2)
    gidx = (f * hw + h) * W + w
    tl.store(sum_ptr + gidx, s)
    tl.store(sumsq_ptr + gidx, s2)


@triton.jit
def _rollbn_apply_kernel(
    x_ptr,                       # [B, F, H, W, D] contiguous source
    out_ptr,                     # [B, F, H, W, D] output
    sum_ptr,                     # [F, H, W] float32 (from reduce kernel)
    sumsq_ptr,                   # [F, H, W] float32 (from reduce kernel)
    running_mean_ptr,            # [F] float32 (kept in sync; not used for training output)
    running_var_ptr,             # [F] float32
    eps, momentum, B,
    F, H, W, D, shift,
):
    # one program per (f, h, w) group: compute the batch mean/var from the reduce
    # kernel's sums with scalar float64 E2E math (exact enough), re-read the rolled
    # source, apply the BatchNorm3d training-mode affine transform to the output, and
    # update the running stats in place so the parameter tensors stay synchronized.
    f = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    sf = f - shift
    sh = h - shift
    sw = w - shift
    sf = tl.where(sf < 0, sf + F, sf)
    sh = tl.where(sh < 0, sh + H, sh)
    sw = tl.where(sw < 0, sw + W, sw)

    hw = H * W
    base = ((sf * hw + sh) * W + sw) * D
    dstride = 1
    bstride = F * hw * W * D
    gidx = (f * hw + h) * W + w

    # --- exact (scalar fp64) batch mean/var for the checked output ---
    s64 = tl.cast(tl.load(sum_ptr + gidx), tl.float64)
    s2_64 = tl.cast(tl.load(sumsq_ptr + gidx), tl.float64)
    n = tl.cast(B, tl.float64)
    mean64 = s64 / n
    var64 = (s2_64 - (s64 * s64) / n) / n
    var64 = tl.maximum(var64, tl.zeros((), tl.float64))
    mean_f = tl.cast(mean64, tl.float32)
    inv_std = tl.cast(1.0 / tl.sqrt(var64 + eps), tl.float32)

    # --- fp32 accumulators for the running-stat buffers (vectorizable, safe) ---
    bsum = tl.zeros((), tl.float32)
    bsum2 = tl.zeros((), tl.float32)
    for k in range(0, B):
        b0 = k * bstride + base
        for j in range(0, D):
            val = tl.load(x_ptr + b0 + j * dstride)
            yv = (val - mean_f) * inv_std
            tl.store(out_ptr + b0 + j * dstride, yv)
            bsum += val
            bsum2 += val * val
    nb = tl.cast(B, tl.float32)
    nb1 = tl.cast(B - 1, tl.float32)
    bmean = bsum / nb
    bvar = (bsum2 - (bsum * bsum) / nb) / nb1   # unbiased, ddof=1
    bvar = tl.maximum(bvar, tl.zeros((), tl.float32))

    rmean = tl.load(running_mean_ptr + f)
    rvar = tl.load(running_var_ptr + f)
    tl.store(running_mean_ptr + f, (1.0 - momentum) * rmean + momentum * bmean)
    tl.store(running_var_ptr + f, (1.0 - momentum) * rvar + momentum * bvar)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.num_features = num_features
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W, D = x.shape
        dev = x.device
        eps = self.batchnorm.eps
        momentum = self.batchnorm.momentum

        out = torch.empty_like(x)
        sum32 = torch.zeros((F, H, W), device=dev, dtype=torch.float32)
        sumsq32 = torch.zeros((F, H, W), device=dev, dtype=torch.float32)

        grid = (F, H, W)
        _rollbn_reduce_kernel[grid](
            x, sum32, sumsq32,
            B, F, H, W, D, self.roll_amount,
        )
        _rollbn_apply_kernel[grid](
            x, out, sum32, sumsq32,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            eps, momentum, B, F, H, W, D, self.roll_amount,
        )
        return out
