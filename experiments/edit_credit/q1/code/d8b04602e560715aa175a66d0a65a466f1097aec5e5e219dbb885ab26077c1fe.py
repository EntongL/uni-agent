import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_groupnorm_kernel(
    x_ptr, out_ptr, running_mean, running_var, weight, bias,
    N, C, HW, num_groups, eps,
    BLOCK_HW: tl.constexpr,
):
    # Each program handles one channel c.
    c = tl.program_id(0)
    # BatchNorm stats over N*HW samples for channel c
    total = N * HW
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < total
        # x is NCHW: index = ((n * C) + c) * HW + h
        ptr = x_ptr + (c * HW) + idx
        vals = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(vals)
        ss += tl.sum(vals * vals)
    mean = s / total
    var = ss / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # GroupNorm: group g = c // (C // num_groups)
    # stats over N * (C//num_groups) * HW samples in the group
    channels_per_group = C // num_groups
    g_start = (c // channels_per_group) * channels_per_group
    gn_total = N * channels_per_group * HW
    gs = tl.zeros((), dtype=tl.float32)
    gss = tl.zeros((), dtype=tl.float32)
    for off in range(0, gn_total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < gn_total
        # group base offset in NCHW: g_start channel, so base = g_start * HW
        # but samples span N batches and channels_per_group channels
        # linear index within group: ((n * channels_per_group) + cc) * HW + hw
        # = n * (channels_per_group * HW) + cc * HW + hw
        # total linear = idx
        n = idx // (channels_per_group * HW)
        rem = idx % (channels_per_group * HW)
        cc = rem // HW
        hw = rem % HW
        # global NCHW index: (n * C + (g_start + cc)) * HW + hw
        gptr = x_ptr + ((n * C + (g_start + cc)) * HW + hw)
        gvals = tl.load(gptr, mask=mask, other=0.0).to(tl.float32)
        gs += tl.sum(gvals)
        gss += tl.sum(gvals * gvals)
    gn_mean = gs / gn_total
    gn_var = gss / gn_total - gn_mean * gn_mean
    gn_rstd = tl.math.rsqrt(gn_var + eps)

    # Apply BatchNorm then GroupNorm for channel c
    for off in range(0, total, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < total
        n = idx // HW
        hw = idx % HW
        ptr = x_ptr + ((n * C + c) * HW + hw)
        vals = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        # BatchNorm
        bn_w = tl.load(weight + c).to(tl.float32)
        bn_b = tl.load(bias + c).to(tl.float32)
        bn_rm = tl.load(running_mean + c).to(tl.float32)
        bn_rv = tl.load(running_var + c).to(tl.float32)
        # use running stats (eval mode) like nn.BatchNorm2d default in inference
        bn_out = (vals - bn_rm) * tl.math.rsqrt(bn_rv + eps) * bn_w + bn_b
        # GroupNorm (no affine)
        gn_out = (bn_out - gn_mean) * gn_rstd
        tl.store(out_ptr + ((n * C + c) * HW + hw), gn_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.batchnorm = nn.BatchNorm2d(num_features)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        eps = self.batchnorm.eps
        grid = (C,)
        _batchnorm_groupnorm_kernel[grid](
            x, out,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            self.batchnorm.weight, self.batchnorm.bias,
            N, C, HW, self.num_groups, eps,
            BLOCK_HW=1024,
        )
        return out
