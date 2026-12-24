import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rep_ilv_tan_kernel(
    x_ptr, out_ptr, src_d_ptr,
    is0, is1, is2, is3, is4,
    o0, o1, o2, o3, o4,
    os0, os1, os2, os3, os4,
    ndim, dim_d, total_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < total_out

    idx = offs

    if ndim == 1:
        c0 = idx
        c1 = tl.zeros_like(idx)
        c2 = tl.zeros_like(idx)
        c3 = tl.zeros_like(idx)
        c4 = tl.zeros_like(idx)
    elif ndim == 2:
        c0 = (idx // os1) % o1
        c1 = idx % o1
        c2 = tl.zeros_like(idx)
        c3 = tl.zeros_like(idx)
        c4 = tl.zeros_like(idx)
    elif ndim == 3:
        c0 = (idx // os2) % o2
        c1 = (idx // os1) % o1
        c2 = idx % o1
        c3 = tl.zeros_like(idx)
        c4 = tl.zeros_like(idx)
    elif ndim == 4:
        c0 = (idx // os3) % o3
        c1 = (idx // os2) % o2
        c2 = (idx // os1) % o1
        c3 = idx % o1
        c4 = tl.zeros_like(idx)
    else:
        c0 = (idx // os4) % o4
        c1 = (idx // os3) % o3
        c2 = (idx // os2) % o2
        c3 = (idx // os1) % o1
        c4 = idx % o1

    if dim_d == 0:
        cd = tl.load(src_d_ptr + c0, mask=m, other=0)
    elif dim_d == 1:
        cd = tl.load(src_d_ptr + c1, mask=m, other=0)
    elif dim_d == 2:
        cd = tl.load(src_d_ptr + c2, mask=m, other=0)
    elif dim_d == 3:
        cd = tl.load(src_d_ptr + c3, mask=m, other=0)
    else:
        cd = tl.load(src_d_ptr + c4, mask=m, other=0)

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
    y = tl.tan(x)
    tl.store(out_ptr + offs, y, mask=m)


def _pad_shape(shape, ndim):
    # row-major strides and shapes padded to 5 dims (extra dims = 1)
    shapes = list(shape)
    # ensure at least 5 entries
    while len(shapes) < 5:
        shapes.append(1)
    shapes = shapes[:5]
    out_strides = [1] * 5
    for i in range(3, -1, -1):
        out_strides[i] = out_strides[i + 1] * shapes[i + 1]
    return shapes, out_strides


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

        vals = None
        if isinstance(values, (list, tuple)):
            vals = torch.tensor(values, dtype=torch.long)

        in_shape = list(x.shape)
        if vals is None:
            r = int(values)
            out_shape = list(in_shape)
            out_shape[dim_d] = in_shape[dim_d] * r
            L = in_shape[dim_d]
            src_d = torch.repeat_interleave(
                torch.arange(L, dtype=torch.long), r
            ).to(x.device)
        else:
            L = in_shape[dim_d]
            out_len = int(vals.sum().item())
            out_shape = list(in_shape)
            out_shape[dim_d] = out_len
            src_d = torch.empty(out_len, dtype=torch.long)
            cum = 0
            for i in range(L):
                a = cum
                b = cum + int(vals[i].item())
                src_d[a:b] = i
                cum = b
            src_d = src_d.to(x.device)

        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total_out = 1
        for s in out_shape:
            total_out *= int(s)

        # input strides (row-major) padded to 5
        in_pad, in_strides = _pad_shape(in_shape, ndim)
        out_pad, out_strides = _pad_shape(out_shape, ndim)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _rep_ilv_tan_kernel[grid](
            x, out, src_d,
            *in_strides,
            *out_pad,
            *out_strides,
            ndim, dim_d, total_out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
