import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_fwd(x_ptr, w_ptr, b_ptr, y_ptr, C, S, eps, Sp: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = pid_bc
    base = (pid_b * C + c) * S
    hi = base + S
    offs = tl.arange(0, Sp)
    m = tl.zeros((Sp,), tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        m += xv
    mean = tl.sum(m) / S
    dev2 = tl.zeros((Sp,), tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dv = xv - mean
        dev2 += dv * dv
    var = tl.sum(dev2) / S
    rstd = 1.0 / tl.sqrt(var + eps)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        yv = (xv - mean) * rstd
        tl.store(y_ptr + idx, yv, mask=mask)


@triton.jit
def _gn_fwd_aff(x_ptr, w_ptr, b_ptr, y_ptr, C, S, eps, Sp: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_b = tl.program_id(1)
    c = pid_bc
    base = (pid_b * C + c) * S
    hi = base + S
    offs = tl.arange(0, Sp)
    m = tl.zeros((Sp,), tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        m += xv
    mean = tl.sum(m) / S
    dev2 = tl.zeros((Sp,), tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        dv = xv - mean
        dev2 += dv * dv
    var = tl.sum(dev2) / S
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w_ptr + c).to(tl.float32)
    bv = tl.load(b_ptr + c).to(tl.float32)
    for s in range(0, S, Sp):
        idx = base + s + offs
        mask = idx < hi
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        yv = (xv - mean) * rstd * wv + bv
        tl.store(y_ptr + idx, yv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_features, num_channels=num_features, eps=eps, affine=affine
        )
        self.affine = affine
        self.eps = float(eps)
        self.C = num_features

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        S = H * W
        eps = self.eps
        flat = x.reshape(-1)
        y = torch.empty_like(x)
        yf = y.reshape(-1)
        # One program per (b, c): a plain 2-D launch over (C, B). All index math is
        # int32 (total elements < 2**31 for this shape) and each program keeps a
        # working set of exactly one (b,c) spatial slice (S elements, tiled in Sp).
        # Per-channel weights/biases are loaded as scalars inside the kernel, so no
        # 1024-element affine tensor is passed to the launcher.
        if self.affine:
            w = self.group_norm.weight
            b = self.group_norm.bias
            _gn_fwd_aff[(C, B)](flat, w, b, yf, C, S, eps, Sp=1024, num_warps=4)
        else:
            dummy = torch.zeros(1, dtype=x.dtype, device=x.device)
            _gn_fwd[(C, B)](flat, dummy, dummy, yf, C, S, eps, Sp=1024, num_warps=4)
        return y
