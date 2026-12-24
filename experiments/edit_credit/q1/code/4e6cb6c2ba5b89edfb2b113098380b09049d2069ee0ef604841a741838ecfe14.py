import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(x_ptr, out_ptr, R, C, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    # out[c] = max over r in [0, R) of x[r, c]
    c = tl.program_id(0)
    base = x_ptr + c
    c_mask = (tl.arange(0, BLOCK_C) < C)
    rmask0 = tl.zeros([BLOCK_R], tl.int32)
    m = tl.full([BLOCK_C], float("-inf"), tl.float32)
    for r0 in range(0, R, BLOCK_R):
        offs = r0 + tl.arange(0, BLOCK_R)
        mask = offs[:, None] < R
        vals = tl.load(base + offs[:, None] * C + tl.arange(0, BLOCK_C)[None, :], mask=mask)
        m = tl.maximum(m, tl.max(vals, 0))
    tl.store(out_ptr + tl.arange(0, BLOCK_C), m, mask=c_mask)


@triton.jit
def _scale_mul_kernel(x_ptr, mx_ptr, out_ptr, R, C, total, scale, BLOCK: tl.constexpr):
    # out[i] = x[i] * scale * mx[c(i)]   where c(i) = i % C
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask)
    c = offs % C
    mx = tl.load(mx_ptr + c, mask=mask)
    res = x * scale * mx
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        dims = self.dims
        ndim = x.dim()
        scaling = float(self.scaling_factor)

        if ndim == 2:
            R = x.shape[0]
            C = x.shape[1]
        elif ndim == 3:
            C = x.shape[dims]
            R = x.shape[dims - 1] * x.shape[dims + 1]
        else:  # ndim == 4 (and general): reduce over dims, group = prod of dims < dims
            C = x.shape[dims]
            R = 1
            for i in range(ndim):
                if i != dims:
                    R = R * x.shape[i]
        R = int(R)
        C = int(C)

        mx = torch.empty(C, device=x.device, dtype=torch.float32)

        BC = triton.next_power_of_2(C)
        BR = 64
        _max_reduce_kernel[(1,)](x, mx, R, C, BR, BC)

        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _scale_mul_kernel[grid](x, mx, out, R, C, total, scaling, BLOCK)
        return out
