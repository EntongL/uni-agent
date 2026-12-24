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
    pid = tl.program_id(0)
    c0 = (pid * 64) // HW
    g0 = c0 % 64

    base = pid.to(tl.int64) * stride_bn + g0.to(tl.int64) * stride_bc

    # ---- pass 1: mean of relu(x) over the group (c0..c0+63, all hw) ----
    mean_acc = tl.zeros([64, BLOCK], dtype=tl.float32)
    for h0 in range(0, HW, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        c = g0 + tl.arange(0, 64)
        mask = (c[:, None] < 64) & (h[None, :] < HW)
        ptrs = base[:, None] + c[:, None] * stride_bc + h[None, :] * stride_bh
        v = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        mean_acc += v
    mean = tl.sum(mean_acc, axis=1) / (64.0 * HW)

    # ---- pass 2: variance of relu(x) over the group ----
    var_acc = tl.zeros([64, BLOCK], dtype=tl.float32)
    for h0 in range(0, HW, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        c = g0 + tl.arange(0, 64)
        mask = (c[:, None] < 64) & (h[None, :] < HW)
        ptrs = base[:, None] + c[:, None] * stride_bc + h[None, :] * stride_bh
        v = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        d = v - mean[:, None]
        var_acc += d * d
    var = tl.sum(var_acc, axis=1) / (64.0 * HW)
    rstd = 1.0 / tl.sqrt(var + eps)

    # ---- pass 3: normalize, apply affine, store ----
    for h0 in range(0, HW, BLOCK):
        h = h0 + tl.arange(0, BLOCK)
        c = g0 + tl.arange(0, 64)
        mask = (c[:, None] < 64) & (h[None, :] < HW)
        ptrs = base[:, None] + c[:, None] * stride_bc + h[None, :] * stride_bh
        v = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
        v = tl.maximum(v, 0.0)
        y = (v - mean[:, None]) * rstd[:, None]
        w = tl.load(W + c, mask=c < 64, other=0.0).to(tl.float32)
        b = tl.load(B + c, mask=c < 64, other=0.0).to(tl.float32)
        y = y * w[:, None] + b[:, None]
        tl.store(Y + ptrs, y.to(Y.dtype.element_ty), mask=mask)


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
            BLOCK=1024,
        )
        return y
