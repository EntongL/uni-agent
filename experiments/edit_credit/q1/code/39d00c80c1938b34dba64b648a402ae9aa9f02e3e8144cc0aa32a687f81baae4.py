import torch
import torch.nn as nn
import triton
import triton.language as tl


# --- Kernel 1: per-channel spatial reduce (sum, sum-of-squares) ---------------
# Layout: axis 0 = channel c, axis 1 = spatial chunk k. Each program loads a
# contiguous 1-D row [base, base+BLK) of x (base = c*HW + k*BLK), so every
# element of x is read exactly once (no 2-D tile crossing a channel boundary,
# no masked-out rows contributing 0). It atomically adds the per-channel partial
# sums into xsum[c]/xsumsq[c] (both length C, zero-initialised by the caller).
#
# The two invariants below are what the prior failed version violated:
#   (a) a spatial row is never re-partitioned into a 2-D (b, s) tile whose
#       flat offset s0 = pid_s*BLK_B*BLK_S drifts off the channel region, and
#   (b) every spatial row k is covered by exactly one program for channel c.
# With base = c*HW + k*BLK and k spanning the full HW/BLK range, both hold.
@triton.jit
def _bn_channel_reduce_kernel(x_ptr, xsum_ptr, xsumsq_ptr,
                              HW, BLK: tl.constexpr):
    c = tl.program_id(0)
    k = tl.program_id(1)
    base = c * HW + k * BLK
    offs = tl.arange(0, BLK)
    x = tl.load(x_ptr + base + offs).to(tl.float32)  # full row, no mask (BLK | HW)
    s = tl.sum(x)
    sq = tl.sum(x * x)
    tl.atomic_add(xsum_ptr + c, s)
    tl.atomic_add(xsumsq_ptr + c, sq)


# --- Kernel 2: per-channel apply normalisation + LeakyReLU --------------------
# Channel pid_c, contiguous spatial row [base, base+BLK). xhat = (x-mean)*rstd,
# out = where(xhat >= 0, xhat, alpha*xhat). BLK | HW so the full row needs no mask.
@triton.jit
def _bn_apply_leaky_kernel(x_ptr, out_ptr, xsum_ptr, xsumsq_ptr,
                           eps, alpha, HW, BLK: tl.constexpr):
    c = tl.program_id(0)
    k = tl.program_id(1)
    base = c * HW + k * BLK
    HWf = HW.to(tl.float32)
    xsum = tl.load(xsum_ptr + c)
    xsumsq = tl.load(xsumsq_ptr + c)
    mean = xsum / HWf
    var = (xsumsq / HWf) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    offs = tl.arange(0, BLK)
    x = tl.load(x_ptr + base + offs).to(tl.float32)
    xhat = (x - mean) * rstd
    y = tl.where(xhat >= 0.0, xhat, alpha * xhat)
    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty))


# Reduce block: pow2, divides HW=1024. 1024/128 = 8 spatial chunks per channel.
_RBLK = 128
# Apply block: pow2, divides HW=1024. 1024/256 = 4 spatial chunks per channel.
_ABLK = 256


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.alpha = float(alpha)
        self.register_buffer("running_mean", torch.zeros(self.num_features, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(self.num_features, dtype=torch.float32))

    def forward(self, x):
        # x: contiguous (N, C, H, W) float32. Training-mode BatchNorm2d (no affine,
        # running stats updated in-place) followed by LeakyReLU.
        B, C, H, W = x.shape
        HW = H * W
        assert x.is_contiguous()
        assert HW % _RBLK == 0 and HW % _ABLK == 0
        out = torch.empty_like(x)
        xsum = torch.zeros(C, dtype=torch.float32, device=x.device)
        xsumsq = torch.zeros(C, dtype=torch.float32, device=x.device)

        _bn_channel_reduce_kernel[(C, HW // _RBLK)](
            x, xsum, xsumsq, HW, BLK=_RBLK)
        _bn_apply_leaky_kernel[(C, HW // _ABLK)](
            x, out, xsum, xsumsq, self.eps, self.alpha, HW, BLK=_ABLK)

        # In-place running-stat EMA in float64 (then float32 writeback) reproduces
        # torch's per-channel BN running update so module state tracks nn.BatchNorm2d.
        eps64 = torch.tensor(float(self.eps), dtype=torch.float64, device=x.device)
        mom64 = torch.tensor(float(self.momentum), dtype=torch.float64, device=x.device)
        HW64 = torch.tensor(float(HW), dtype=torch.float64, device=x.device)
        mean64 = (xsum.to(torch.float64) / HW64)
        var64 = (xsumsq.to(torch.float64) / HW64) - mean64 * mean64
        new_rm = (1.0 - mom64) * self.running_mean.to(torch.float64) + mom64 * mean64
        new_rv = (1.0 - mom64) * self.running_var.to(torch.float64) + mom64 * var64
        self.running_mean.data.copy_(new_rm.to(torch.float32))
        self.running_var.data.copy_(new_rv.to(torch.float32))
        return out
