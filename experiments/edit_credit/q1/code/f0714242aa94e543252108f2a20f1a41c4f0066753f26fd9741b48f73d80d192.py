import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_mean_var_kernel(
    x_ptr, mean_ptr, var_ptr,
    N, C, HW, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * HW
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs = offs_h[:, None] * W + offs_w[None, :]
    s1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    s2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for n in tl.range(0, N):
        ptr = x_ptr + n * (C * HW) + base + offs
        x = tl.load(ptr)
        s1 += x
        s2 += x * x
    cnt = HW * N
    mean = tl.sum(s1) / cnt
    var = tl.sum(s2) / cnt - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _gn_apply_kernel(
    x_ptr, out_ptr, mean_ptr, var_ptr, w_ptr, b_ptr,
    N, C, HW, W, eps,
    AFFINE: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    c = tl.program_id(0)
    base = c * HW
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs = offs_h[:, None] * W + offs_w[None, :]
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    rstd = 1.0 / tl.sqrt(var + eps)
    if AFFINE:
        w = tl.load(w_ptr + c)
        b = tl.load(b_ptr + c)
    for n in tl.range(0, N):
        src = x_ptr + n * (C * HW) + base + offs
        dst = out_ptr + n * (C * HW) + base + offs
        x = tl.load(src)
        y = (x - mean) * rstd
        if AFFINE:
            y = y * w + b
        tl.store(dst, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.eps = float(eps)
        self.affine = bool(affine)
        self.num_features = int(num_features)
        self.group_norm = nn.GroupNorm(
            num_groups=num_features, num_channels=num_features,
            eps=eps, affine=affine)

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        dev = x.device
        out = torch.empty_like(x)

        mean = torch.empty((C,), device=dev, dtype=x.dtype)
        var = torch.empty((C,), device=dev, dtype=x.dtype)

        _gn_mean_var_kernel[(C,)](
            x, mean, var, N, C, HW, W,
            BLOCK_H=H, BLOCK_W=W,
        )
        _gn_apply_kernel[(C,)](
            x, out, mean, var,
            self.group_norm.weight, self.group_norm.bias,
            N, C, HW, W, self.eps,
            AFFINE=self.affine, BLOCK_H=H, BLOCK_W=W,
        )
        return out
