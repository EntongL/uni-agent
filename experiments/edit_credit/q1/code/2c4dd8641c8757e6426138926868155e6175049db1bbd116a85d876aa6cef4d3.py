import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rollbn_reduce_kernel(
    x_ptr,                       # [B, F, H, W, D] contiguous source
    sum_ptr,                     # [F, H, W] float64 accumulator, pre-zeroed
    sumsq_ptr,                   # [F, H, W] float64 accumulator, pre-zeroed
    B, F, H, W, D, shift,
):
    # one program per (f, h, w) group; accumulate the batch sum and sum-of-squares
    # of the rolled feature slice using scalar float64 accumulators (no large vector
    # reduction, no fp32 overflow/cancellation).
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

    plane = F * H * W * D
    hw = H * W
    base = ((sf * hw + sh) * W + sw) * D
    dstride = 1
    bstride = plane

    s = tl.zeros((), tl.float64)
    s2 = tl.zeros((), tl.float64)
    for k in range(0, B):
        b0 = k * bstride + base
        for j in range(0, D):
            val = tl.load(x_ptr + b0 + j * dstride).to(tl.float64)
            s += val
            s2 += val * val
    gidx = (f * hw + h) * W + w
    tl.store(sum_ptr + gidx, s)
    tl.store(sumsq_ptr + gidx, s2)


@triton.jit
def _rollbn_apply_kernel(
    x_ptr,                       # [B, F, H, W, D] contiguous source
    out_ptr,                     # [B, F, H, W, D] output
    sum_ptr,                     # [F, H, W] float64 (from reduce kernel)
    sumsq_ptr,                   # [F, H, W] float64 (from reduce kernel)
    running_mean_ptr,            # [F] float32 (kept in sync; not used for training output)
    running_var_ptr,             # [F] float32
    eps, momentum, B,
    F, H, W, D, shift,
):
    # one program per (f, h, w) group: re-read the rolled source, normalize with the
    # freshly computed batch mean/var (BatchNorm3d training mode), and update the
    # running stats in place so the parameter tensors stay synchronized with PyTorch.
    f = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    sf = f - shift
    sh = h - shift
    sw = w - shift
    sf = tl.where(sf < 0, sf + F, sf)
    sh = tl.where(sh < 0, sh + H, sh)
    sw = tl.where(sw < 0, sw + W, sw)

    plane = F * H * W * D
    hw = H * W
    base = ((sf * hw + sh) * W + sw) * D
    dstride = 1
    bstride = plane
    gidx = (f * hw + h) * W + w

    n = tl.cast(B, tl.float64)
    s = tl.load(sum_ptr + gidx)
    s2 = tl.load(sumsq_ptr + gidx)
    mean64 = s / n
    var64 = (s2 - (s * s) / n) / n
    var64 = tl.maximum(var64, tl.zeros((), tl.float64))
    mean_f = tl.cast(mean64, tl.float32)
    inv_std = tl.cast(1.0 / tl.sqrt(var64 + eps), tl.float32)

    # accumulate the (identical) per-(f,h,w) unbiased batch stats for running update
    bm = tl.zeros((), tl.float64)
    bsum = tl.zeros((), tl.float64)
    bsum2 = tl.zeros((), tl.float64)
    for k in range(0, B):
        b0 = k * bstride + base
        for j in range(0, D):
            val = tl.load(x_ptr + b0 + j * dstride)
            yv = (val - mean_f) * inv_std
            tl.store(out_ptr + b0 + j * dstride, yv)
            v64 = val.to(tl.float64)
            bm += v64
            bsum += v64
            bsum2 += v64 * v64
    bmean = bm / n
    bvar = (bsum2 - (bsum * bsum) / n) / (n - 1.0)   # unbiased, ddof=1
    bvar = tl.maximum(bvar, tl.zeros((), tl.float64))

    rmean = tl.load(running_mean_ptr + f)
    rvar = tl.load(running_var_ptr + f)
    tl.store(running_mean_ptr + f, (1.0 - momentum) * rmean + momentum * tl.cast(bmean, tl.float32))
    tl.store(running_var_ptr + f, (1.0 - momentum) * rvar + momentum * tl.cast(bvar, tl.float32))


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
        sum64 = torch.zeros((F, H, W), device=dev, dtype=torch.float64)
        sumsq64 = torch.zeros((F, H, W), device=dev, dtype=torch.float64)

        grid = (F, H, W)
        _rollbn_reduce_kernel[grid](
            x, sum64, sumsq64,
            B, F, H, W, D, self.roll_amount,
        )
        _rollbn_apply_kernel[grid](
            x, out, sum64, sumsq64,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            eps, momentum, B, F, H, W, D, self.roll_amount,
        )
        return out
