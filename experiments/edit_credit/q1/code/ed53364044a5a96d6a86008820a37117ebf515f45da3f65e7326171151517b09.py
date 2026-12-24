import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_groupnorm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    hw, num_channels, num_groups, g_size, eps,
    BLOCK: tl.constexpr,
):
    # one program per (batch, channel)
    pid = tl.program_id(0)
    b = pid // num_channels
    c = pid % num_channels
    cpg = num_channels // num_groups
    g = c // cpg
    g_off = g * g_size
    base = g_off + b * hw
    hw_total = hw.to(tl.float32)

    # this channel's affine parameters
    w = tl.load(w_ptr + c).to(tl.float32)
    bb = tl.load(b_ptr + c).to(tl.float32)

    # ---- pass 1: sum of relu(x) over the group ----
    s = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, g_size, BLOCK):
        idx = base + off + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + idx).to(tl.float32)
        v = tl.maximum(v, 0.0)
        s += v
    mean = tl.sum(s) / hw_total

    # ---- pass 2: variance ----
    ss = tl.zeros([BLOCK], dtype=tl.float32)
    for off in range(0, g_size, BLOCK):
        idx = base + off + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + idx).to(tl.float32)
        v = tl.maximum(v, 0.0)
        d = v - mean
        ss += d * d
    var = tl.sum(ss) / hw_total
    inv_std = 1.0 / tl.sqrt(var + eps)

    # ---- pass 3: normalize + affine, store (over the whole group) ----
    for off in range(0, g_size, BLOCK):
        idx = base + off + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + idx).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * inv_std * w + bb
        tl.store(out_ptr + idx, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        hw = H * W
        g_size = (C // self.num_groups) * hw
        out = torch.empty_like(x)
        grid = (B * C,)
        _relu_groupnorm_kernel[grid](
            x, self.weight, self.bias, out,
            hw, C, self.num_groups, g_size, self.eps,
            BLOCK=1024,
        )
        return out
