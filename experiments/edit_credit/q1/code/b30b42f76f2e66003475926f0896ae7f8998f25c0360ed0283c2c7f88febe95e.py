import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_groupnorm_kernel(
    X, W, B, Y,
    HW,
    stride_bn, stride_bc, stride_bh, stride_bw, stride_bb,
    eps,
    BLOCK: tl.constexpr,
):
    # one program per (batch, channel); the group is 64 channels wide
    pid = tl.program_id(0)
    c0 = (pid * 64) // HW
    g0 = c0 % 64

    base = pid.to(tl.int64) * stride_bn + g0.to(tl.int64) * stride_bc

    # ---- pass 1: sum of relu(x) per channel (8-channel slices), then group mean ----
    sum_acc = tl.zeros([64], dtype=tl.float32)
    for h0 in range(0, HW, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        for cc in tl.static_range(0, 64, 8):
            c = cc + tl.arange(0, 8)
            mask = (h[None, :] < HW)
            ptrs = base + c[:, None] * stride_bc + h[None, :] * stride_bh
            v = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
            v = tl.maximum(v, 0.0)
            sum_acc += tl.sum(v, axis=1)
    mean = tl.sum(sum_acc) / (64.0 * HW)

    # ---- pass 2: sum of squared deviations, then group variance ----
    var_acc = tl.zeros([64], dtype=tl.float32)
    for h0 in range(0, HW, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        for cc in tl.static_range(0, 64, 8):
            c = cc + tl.arange(0, 8)
            mask = (h[None, :] < HW)
            ptrs = base + c[:, None] * stride_bc + h[None, :] * stride_bh
            v = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
            v = tl.maximum(v, 0.0)
            d = v - mean
            var_acc += tl.sum(d * d, axis=1)
    var = tl.sum(var_acc) / (64.0 * HW)
    rstd = 1.0 / tl.sqrt(var + eps)

    # this program's channel index (scalar)
    csc = pid % 64
    w = tl.load(W + csc).to(tl.float32)
    b = tl.load(B + csc).to(tl.float32)

    # ---- pass 3: normalize this channel, apply affine, store ----
    for h0 in range(0, HW, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        mask = h < HW
        ptr = base + csc * stride_bc + h * stride_bh
        v = tl.load(X + ptr, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean) * rstd * w + b
        tl.store(Y + ptr, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_groups, num_channels, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_groups, num_channels=num_channels, eps=eps, affine=affine
        )

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        y = torch.empty_like(x)

        grid = (B * C,)
        _relu_groupnorm_kernel[grid](
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            y,
            HW,
            x.stride(0), x.stride(1), x.stride(2),
            self.group_norm.weight.stride(0),
            self.group_norm.bias.stride(0),
            self.group_norm.eps,
            BLOCK=8,
        )
        return y
