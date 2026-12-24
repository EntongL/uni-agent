import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_tan_kernel(x_ptr, out_ptr, shp_ptr, ndim, dim, r, inner, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    mask = offs < inner

    s = tl.arange(0, 8)
    dimv = tl.where(s == dim, r, 1)
    inner_s = tl.where((s == dim) | (s >= ndim), 1, tl.load(shp_ptr + s, mask=(s < ndim), other=1))

    # out index = (r*outer + k)*inner + t ; x index = (outer + floor(k/r))*inner + t
    outer = offs // inner
    t = offs - outer * inner
    k = offs // (r * inner)
    kk = offs - k * (r * inner)

    # linear out offset
    a = tl.zeros((TILE, 8), dtype=tl.int64)
    a = tl.where((tl.arange(0, 8)[None, :] == dim), outer * r + kk, a)
    a = tl.where((tl.arange(0, 8)[None, :] < ndim) & (tl.arange(0, 8)[None, :] != dim), t, a)
    off_o = tl.sum(a * inner_s[None, :], axis=1)

    # linear x offset
    b = tl.zeros((TILE, 8), dtype=tl.int64)
    b = tl.where((tl.arange(0, 8)[None, :] == dim), outer + kk // r, b)
    b = tl.where((tl.arange(0, 8)[None, :] < ndim) & (tl.arange(0, 8)[None, :] != dim), t, b)
    off_x = tl.sum(b * inner_s[None, :], axis=1)

    v = tl.load(x_ptr + off_x, mask=mask)
    r_ = tl.sin(v) / tl.cos(v)
    tl.store(out_ptr + off_o, r_, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        ndim = x.dim()
        dim = self.repeat_interleave_dim
        if dim < 0:
            dim = ndim + dim
        shape = list(x.shape)
        r = self.repeat_interleave_values

        # contiguous x with dims in natural order, flat row-major
        xc = x.contiguous()
        R = shape[dim]

        # out shape / total
        new_shape = list(shape)
        new_shape[dim] = R * r
        out = torch.empty(new_shape, device=x.device, dtype=x.dtype)

        inner = out.numel() // (R * r)
        shp = torch.tensor(shape, device=x.device, dtype=torch.int32)

        TILE = 256
        grid = (triton.cdiv(inner, TILE),)
        _rep_tan_kernel[grid](xc, out, shp, ndim, dim, r, inner, TILE=TILE)
        return out
