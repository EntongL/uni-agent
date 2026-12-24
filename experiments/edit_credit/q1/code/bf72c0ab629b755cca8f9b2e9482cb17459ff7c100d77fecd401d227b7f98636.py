import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_kernel(
    x_ptr, out_ptr, running_mean, running_var, weight, bias,
    N, C, H, W, eps,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    # mean and var over H*W for this (n, c)
    hw = H * W
    offs = tl.arange(0, BLOCK_HW)
    base = ((n * C + c) * H * W)
    # sum over all hw elements
    total = 0.0
    total_sq = 0.0
    for start in range(0, hw, BLOCK_HW):
        idx = start + offs
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = total / hw
    var = total_sq / hw - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight + c)
    b = tl.load(bias + c)
    out_base = ((n * (C) + c) * H * W)
    for start in range(0, hw, BLOCK_HW):
        idx = start + offs
        mask = idx < hw
        v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        y = (v - mean) * rstd * w + b
        tl.store(out_ptr + out_base + idx, y, mask=mask)


@triton.jit
def _cat_kernel(
    a_ptr, b_ptr, out_ptr,
    C1, C2, HW,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    if c < C1:
        base = (n * C1 + c) * HW
        offs = tl.arange(0, BLOCK_HW)
        for start in range(0, HW, BLOCK_HW):
            idx = start + offs
            mask = idx < HW
            v = tl.load(a_ptr + base + idx, mask=mask, other=0.0)
            out_c = c
            tl.store(out_ptr + (n * (C1 + C2) + out_c) * HW + idx, v, mask=mask)
    else:
        c2 = c - C1
        base = (n * C2 + c2) * HW
        offs = tl.arange(0, BLOCK_HW)
        for start in range(0, HW, BLOCK_HW):
            idx = start + offs
            mask = idx < HW
            v = tl.load(b_ptr + base + idx, mask=mask, other=0.0)
            tl.store(out_ptr + (n * (C1 + C2) + c) * HW + idx, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        # BatchNorm2d defaults
        self.register_buffer('rm1', torch.zeros(num_features1))
        self.register_buffer('rv1', torch.ones(num_features1))
        self.register_buffer('rw1', torch.ones(num_features1))
        self.register_buffer('rb1', torch.zeros(num_features1))
        self.register_buffer('rm2', torch.zeros(num_features2))
        self.register_buffer('rv2', torch.ones(num_features2))
        self.register_buffer('rw2', torch.ones(num_features2))
        self.register_buffer('rb2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        BLOCK_HW = 1024
        grid1 = (N, C1)
        _bn2d_kernel[grid1](
            x1, out1, self.rm1, self.rv1, self.rw1, self.rb1,
            N, C1, H, W, self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        grid2 = (N, C2)
        _bn2d_kernel[grid2](
            x2, out2, self.rm2, self.rv2, self.rw2, self.rb2,
            N, C2, H, W, self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)
        grid3 = (N, C1 + C2)
        _cat_kernel[grid3](
            out1, out2, out,
            C1, C2, HW,
            BLOCK_HW=BLOCK_HW,
        )
        return out
