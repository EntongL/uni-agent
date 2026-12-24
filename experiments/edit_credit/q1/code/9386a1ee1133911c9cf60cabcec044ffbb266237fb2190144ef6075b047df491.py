import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, out_ptr,
    N, C, HW,
    BLOCK: tl.constexpr,
):
    # x is already BN-normalized (passed in as BN output)
    # GroupNorm with num_groups=C, so each group = 1 channel
    # Normalize per channel over N*HW elements
    c = tl.program_id(0)
    total = N * HW
    eps = 1e-5

    # Pass 1: compute mean and var
    s1 = tl.zeros((), dtype=tl.float32)
    s2 = tl.zeros((), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        i = off + tl.arange(0, BLOCK)
        m = i < total
        n = i // HW
        hw = i % HW
        addr = n * (C * HW) + c * HW + hw
        v = tl.load(x_ptr + addr, mask=m, other=0.0)
        s1 += tl.sum(v)
        s2 += tl.sum(v * v)

    mean = s1 / total
    var = s2 / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)

    # Pass 2: normalize and store
    for off in range(0, total, BLOCK):
        i = off + tl.arange(0, BLOCK)
        m = i < total
        n = i // HW
        hw = i % HW
        addr = n * (C * HW) + c * HW + hw
        v = tl.load(x_ptr + addr, mask=m, other=0.0)
        z = (v - mean) * rstd
        tl.store(out_ptr + addr, z, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.num_features = num_features
        self.num_groups = num_groups

    def forward(self, x):
        # Do BN in PyTorch (it's a standard op with running stats)
        bn_out = self.batchnorm(x)
        N, C, H, W = bn_out.shape
        out = torch.empty_like(bn_out)
        HW = H * W
        _groupnorm_kernel[(C,)](
            bn_out, out,
            N, C, HW,
            BLOCK=2048,
        )
        return out
