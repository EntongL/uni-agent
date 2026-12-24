import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rollbn_reduce_kernel(
    x_ptr,                       # [B, F, H, W, D] contiguous source
    mu_ptr,                      # [F, H, W] float32 per-group batch mean
    var_ptr,                     # [F, H, W] float32 per-group batch variance (biased, ddof=0)
    B, F, H, W, D, shift,
):
    # one program per (f, h, w) group.  BatchNorm3d training mode reduces over the
    # batch dim (N = B*H*W) for each (f, h, w).  We compute the mean with a Kahan
    # compensated two-pass reduction (pass 1: sum x / N; pass 2: sum (x-mu)^2 / N) so
    # the statistics are far more accurate than a naive fp32 accumulation, then write
    # one mean and one variance cell per group.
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
    plane = F * hw * W * D
    base = ((sf * hw + sh) * W + sw) * D
    d = tl.arange(0, 32)
    dmask = d < D
    Nf = tl.cast(B * H * W, tl.float32)

    # ---- pass 1: compensated sum of x over all N samples -> mean ----
    S1 = tl.zeros((), tl.float32)
    C1 = tl.zeros((), tl.float32)
    for k in range(0, B):
        v = tl.load(x_ptr + k * plane + base + d, mask=dmask, other=0.0)
        y = v - C1
        t = S1 + y
        C1 = (t - S1) - y
        S1 = t
    mu = S1 / Nf

    # ---- pass 2: compensated sum of (x-mu)^2 over all N samples -> variance ----
    S2 = tl.zeros((), tl.float32)
    C2 = tl.zeros((), tl.float32)
    for k in range(0, B):
        v = tl.load(x_ptr + k * plane + base + d, mask=dmask, other=0.0)
        d2 = (v - mu) * (v - mu)
        y = d2 - C2
        t = S2 + y
        C2 = (t - S2) - y
        S2 = t
    var = S2 / Nf

    gidx = (f * hw + h) * W + w
    tl.store(mu_ptr + gidx, mu)
    tl.store(var_ptr + gidx, var)


@triton.jit
def _rollbn_apply_kernel(
    x_ptr,                       # [B, F, H, W, D] contiguous source
    out_ptr,                     # [B, F, H, W, D] output
    mu_ptr,                      # [F, H, W] float32 (from reduce kernel)
    var_ptr,                     # [F, H, W] float32 (from reduce kernel)
    running_mean_ptr,            # [F] float32 (kept in sync; not used for training output)
    running_var_ptr,             # [F] float32
    eps, momentum, B,
    F, H, W, D, shift,
):
    # one program per (f, h, w) group: load the group mean/var, re-read the rolled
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
    plane = F * hw * W * D
    base = ((sf * hw + sh) * W + sw) * D
    dstride = 1
    gidx = (f * hw + h) * W + w

    mu = tl.load(mu_ptr + gidx)
    var = tl.load(var_ptr + gidx)
    var = tl.maximum(var, tl.zeros((), tl.float32))
    inv_std = 1.0 / tl.sqrt(var + eps)

    d = tl.arange(0, 32)
    dmask = d < D
    # accumulate unbiased (ddof=1) batch mean/var for the running-stat buffers
    bsum = tl.zeros((), tl.float32)
    bsum2 = tl.zeros((), tl.float32)
    for k in range(0, B):
        v = tl.load(x_ptr + k * plane + base + d, mask=dmask, other=0.0)
        yv = (v - mu) * inv_std
        tl.store(out_ptr + k * plane + base + d, yv, mask=dmask)
        bsum += tl.sum(v)
        bsum2 += tl.sum(v * v)

    nb = tl.cast(B, tl.float32)
    nb1 = tl.cast(B - 1, tl.float32)
    bmean = bsum / nb
    bvar = (bsum2 - (bsum * bsum) / nb) / nb1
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
        mu32 = torch.empty((F, H, W), device=dev, dtype=torch.float32)
        var32 = torch.empty((F, H, W), device=dev, dtype=torch.float32)

        grid = (F, H, W)
        _rollbn_reduce_kernel[grid](
            x, mu32, var32,
            B, F, H, W, D, self.roll_amount,
        )
        _rollbn_apply_kernel[grid](
            x, out, mu32, var32,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            eps, momentum, B, F, H, W, D, self.roll_amount,
        )
        return out
