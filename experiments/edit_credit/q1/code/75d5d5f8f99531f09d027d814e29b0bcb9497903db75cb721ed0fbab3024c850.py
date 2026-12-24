import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_batch_reduce_kernel(x_ptr, xsum_ptr, xsumsq_ptr,
                            H, W, HW,
                            BLK_B: tl.constexpr, BLK_S: tl.constexpr):
    # x is contiguous (N, C, H, W); channel c row starts at flat offset c*HW (len HW).
    # Each program owns BLK_B consecutive channels and BLK_S consecutive spatial
    # positions; it reads the contiguous block [s0, s0+BLK_B*BLK_S) as a (BLK_B, BLK_S)
    # tile (no strided gathers, no cross-lane reduction) and atomicAdds its per-channel
    # sums into xsum[c]/xsumsq[c] (both length C, zero-init by the caller).
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    c = pid_b * BLK_B + tl.arange(0, BLK_B)
    s0 = pid_s * BLK_B * BLK_S
    base = x_ptr + s0 + c[:, None] * HW
    offs = tl.arange(0, BLK_B * BLK_S)
    s = s0 + offs
    mask = s < HW
    x = tl.load(base + offs[None, :], mask=mask[None, :], other=0.0).to(tl.float32)
    xsum_c = tl.sum(x, 1)
    xsumsq_c = tl.sum(x * x, 1)
    tl.atomic_add(xsum_ptr + c, xsum_c)
    tl.atomic_add(xsumsq_ptr + c, xsumsq_c)


@triton.jit
def _bn_apply_leaky_kernel(x_ptr, out_ptr, xsum_ptr, xsumsq_ptr,
                           eps, alpha,
                           HW, BLK_S: tl.constexpr):
    # Channel pid_c, contiguous spatial block [s0, s0+BLK_S).
    # xhat = (x - mean) * rstd ; out = where(xhat >= 0, xhat, alpha * xhat).
    c = tl.program_id(0)
    s0 = tl.program_id(1)
    HWf = HW.to(tl.float32)
    xsum = tl.load(xsum_ptr + c)
    xsumsq = tl.load(xsumsq_ptr + c)
    mean = xsum / HWf
    var = (xsumsq / HWf) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    s = s0 * BLK_S + tl.arange(0, BLK_S)
    m = s < HW
    x = tl.load(x_ptr + c * HW + s, mask=m, other=0.0).to(tl.float32)
    xhat = (x - mean) * rstd
    y = tl.where(xhat >= 0.0, xhat, alpha * xhat)
    tl.store(out_ptr + c * HW + s, y.to(out_ptr.dtype.element_ty), mask=m)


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
        out = torch.empty_like(x)
        xsum = torch.zeros(C, dtype=torch.float32, device=x.device)
        xsumsq = torch.zeros(C, dtype=torch.float32, device=x.device)
        BLK_B = 8
        BLK_S = 32
        SB = BLK_B * BLK_S
        n_s = (HW + SB - 1) // SB
        grid_r = (C // BLK_B, n_s)
        _bn_batch_reduce_kernel[grid_r](x, xsum, xsumsq, H, W, HW, BLK_B=BLK_B, BLK_S=BLK_S)
        BLK_S2 = 128
        n_s2 = (HW + BLK_S2 - 1) // BLK_S2
        grid_a = (C, n_s2)
        _bn_apply_leaky_kernel[grid_a](x, out, xsum, xsumsq, self.eps, self.alpha,
                                       HW, BLK_S=BLK_S2)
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
