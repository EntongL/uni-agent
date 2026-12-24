import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_tan_kernel(
    x_ptr, out_ptr, bound_ptr,
    is0, is1, is2, is3, is4,
    o0, o1, o2, o3, o4,
    os0, os1, os2, os3, os4,
    ndim, dim_d, total_out,
    mode, r, L,
    BLOCK_SIZE: tl.constexpr,
    MAXB: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total_out

    idx = offs.to(tl.int64)
    zero64 = tl.zeros_like(idx)

    if ndim == 1:
        c0 = idx
        c1 = zero64
        c2 = zero64
        c3 = zero64
        c4 = zero64
    elif ndim == 2:
        c0 = (idx // os1) % o1
        c1 = idx % o1
        c2 = zero64
        c3 = zero64
        c4 = zero64
    elif ndim == 3:
        c0 = (idx // os2) % o2
        c1 = (idx // os1) % o1
        c2 = idx % o1
        c3 = zero64
        c4 = zero64
    elif ndim == 4:
        c0 = (idx // os3) % o3
        c1 = (idx // os2) % o2
        c2 = (idx // os1) % o1
        c3 = idx % o1
        c4 = zero64
    else:
        c0 = (idx // os4) % o4
        c1 = (idx // os3) % o3
        c2 = (idx // os2) % o2
        c3 = (idx // os1) % o1
        c4 = idx % o1

    if dim_d == 0:
        cd0 = c0
    elif dim_d == 1:
        cd0 = c1
    elif dim_d == 2:
        cd0 = c2
    elif dim_d == 3:
        cd0 = c3
    else:
        cd0 = c4

    if mode == 0:
        cd = cd0 // r
    else:
        j = tl.arange(0, MAXB)
        jm = (j >= 1) & (j <= L)
        bnd = tl.load(bound_ptr + j, mask=jm, other=0)
        cmp = (cd0[:, None] >= bnd[None, :]) & jm[None, :]
        cd = tl.sum(cmp.to(tl.int64), axis=1)

    if dim_d == 0:
        ic0 = cd
        ic1 = c1
        ic2 = c2
        ic3 = c3
        ic4 = c4
    elif dim_d == 1:
        ic0 = c0
        ic1 = cd
        ic2 = c2
        ic3 = c3
        ic4 = c4
    elif dim_d == 2:
        ic0 = c0
        ic1 = c1
        ic2 = cd
        ic3 = c3
        ic4 = c4
    elif dim_d == 3:
        ic0 = c0
        ic1 = c1
        ic2 = c2
        ic3 = cd
        ic4 = c4
    else:
        ic0 = c0
        ic1 = c1
        ic2 = c2
        ic3 = c3
        ic4 = cd

    in_lin = ic0 * is0 + ic1 * is1 + ic2 * is2 + ic3 * is3 + ic4 * is4

    x = tl.load(x_ptr + in_lin, mask=m)
    y = tl.sin(x) / tl.cos(x)
    tl.store(out_ptr + offs, y, mask=m)


def _strides5(shape):
    # row-major strides and padded shapes, explicit (no loops)
    s = list(shape) + [1] * (5 - len(shape))
    st4 = 1
    st3 = s[4] * st4
    st2 = s[3] * st3
    st1 = s[2] * st2
    st0 = s[1] * st1
    return s, [st0, st1, st2, st3, st4]


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        values = self.repeat_interleave_values
        dim_d = self.repeat_interleave_dim % ndim

        in_shape = list(x.shape)
        if isinstance(values, (list, tuple)):
            mode = 1
            r = 0
            L = in_shape[dim_d]
            vals = torch.tensor(values, dtype=torch.long)
            bound = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), vals]), 0)
            bound = bound.to(x.device)
            out_len = sum(values)
        else:
            mode = 0
            r = int(values)
            L = 0
            bound = torch.zeros(1, dtype=torch.long, device=x.device)
            out_len = in_shape[dim_d] * r

        out_shape = list(in_shape)
        out_shape[dim_d] = out_len

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total_out = math.prod([int(s) for s in out_shape])

        in_pad, in_strides = _strides5(in_shape)
        out_pad, out_strides = _strides5(out_shape)

        BLOCK_SIZE = 256
        MAXB = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _rep_ilv_tan_kernel[grid](
            x, out, bound,
            *in_strides,
            *out_pad,
            *out_strides,
            ndim, dim_d, total_out,
            mode, r, L,
            BLOCK_SIZE=BLOCK_SIZE,
            MAXB=MAXB,
        )
        return out
