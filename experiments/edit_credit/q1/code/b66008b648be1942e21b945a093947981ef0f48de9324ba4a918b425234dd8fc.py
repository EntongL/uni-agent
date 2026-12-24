import torch
import torch.nn as nn
import triton
import triton.language as tl


# GroupNorm with num_groups == num_channels: each channel is its own group.
# Statistics are computed over H*W for each (n, c) independently (N is NOT pooled).
# Layout NCHW contiguous.
#
# The flattened (n, c) index space has NC = N*C entries, which can exceed the
# 65535-program launch limit. We launch a fixed grid of 256 programs and tile
# that space with a strided loop indexed by tl.program_id(0) / tl.num_programs(0).


@triton.jit
def _gn_mean_var_kernel(
    x_ptr, mean_ptr, var_ptr,
    NC, C, HW, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs = offs_h[:, None] * W + offs_w[None, :]
    for k in tl.range(pid, NC, nprog):
        n = k // C
        c = k % C
        base = n * (C * HW) + c * HW
        s1 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
        s2 = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
        x = tl.load(x_ptr + base + offs)
        s1 += x
        s2 += x * x
        mean = tl.sum(s1) / HW
        var = tl.sum(s2) / HW - mean * mean
        tl.store(mean_ptr + k, mean)
        tl.store(var_ptr + k, var)


@triton.jit
def _gn_apply_kernel(
    x_ptr, out_ptr, mean_ptr, var_ptr, w_ptr, b_ptr,
    NC, C, HW, W, eps,
    AFFINE: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)
    offs = offs_h[:, None] * W + offs_w[None, :]
    for k in tl.range(pid, NC, nprog):
        n = k // C
        c = k % C
        base = n * (C * HW) + c * HW
        mean = tl.load(mean_ptr + k)
        var = tl.load(var_ptr + k)
        rstd = 1.0 / tl.sqrt(var + eps)
        x = tl.load(x_ptr + base + offs)
        y = (x - mean) * rstd
        if AFFINE:
            w = tl.load(w_ptr + c)
            b = tl.load(b_ptr + c)
            y = y * w + b
        tl.store(out_ptr + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.eps = float(eps)
        self.affine = bool(affine)
        self.num_features = int(num_features)
        # Match nn.GroupNorm affine init defaults: weight=1, bias=0.
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        NC = N * C
        dev = x.device
        out = torch.empty_like(x)

        mean = torch.empty((NC,), device=dev, dtype=x.dtype)
        var = torch.empty((NC,), device=dev, dtype=x.dtype)

        NUM_PROG = 256
        _gn_mean_var_kernel[(NUM_PROG,)](
            x, mean, var, NC, C, HW, W,
            BLOCK_H=H, BLOCK_W=W,
        )
        _gn_apply_kernel[(NUM_PROG,)](
            x, out, mean, var,
            self.weight, self.bias,
            NC, C, HW, W, self.eps,
            AFFINE=self.affine, BLOCK_H=H, BLOCK_W=W,
        )
        return out
