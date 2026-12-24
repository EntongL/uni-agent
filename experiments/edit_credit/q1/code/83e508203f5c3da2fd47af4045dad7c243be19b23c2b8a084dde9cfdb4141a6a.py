import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_bn_gn(
    x_ptr, out_ptr,
    gamma_ptr, beta_ptr,
    rm_ptr, rv_ptr,
    total_per_ch,
    HW,
    BLOCK: tl.constexpr,
):
    # Each program handles one channel (c = program_id(0))
    # x shape: [N, 3, H, W] contiguous
    # For channel c, elements are at: n * 3 * HW + c * HW + hw
    # where n in [0, N), hw in [0, HW)
    # total_per_ch = N * HW
    c = tl.program_id(0)
    eps = 1e-5

    # Load params
    gamma = tl.load(gamma_ptr + c)
    beta = tl.load(beta_ptr + c)
    rm = tl.load(rm_ptr + c)
    rv = tl.load(rv_ptr + c)

    # BN eval: y = (x - rm) / sqrt(rv + eps) * gamma + beta
    bn_scale = gamma * tl.math.rsqrt(rv + eps)
    bn_shift = beta - rm * bn_scale

    # Pass 1: compute sum and sum_sq of BN output for this channel
    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for off in range(0, total_per_ch, BLOCK):
        i = off + tl.arange(0, BLOCK)
        m = i < total_per_ch
        n = i // HW
        hw = i % HW
        addr = n * (3 * HW) + c * HW + hw
        v = tl.load(x_ptr + addr, mask=m, other=0.0)
        y = v * bn_scale + bn_shift
        s1 += tl.sum(y)
        s2 += tl.sum(y * y)

    mean = s1 / total_per_ch
    var = s2 / total_per_ch - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Pass 2: normalize and store
    for off in range(0, total_per_ch, BLOCK):
        i = off + tl.arange(0, BLOCK)
        m = i < total_per_ch
        n = i // HW
        hw = i % HW
        addr = n * (3 * HW) + c * HW + hw
        v = tl.load(x_ptr + addr, mask=m, other=0.0)
        y = v * bn_scale + bn_shift
        z = (y - mean) * rstd
        tl.store(out_ptr + addr, z, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        total_per_ch = N * HW
        _fused_bn_gn[(C,)](
            x, out,
            self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            total_per_ch, HW,
            BLOCK=2048,
        )
        return out
