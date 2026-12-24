import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ri_tan_flat(x_ptr, y_ptr, r, m, total, BLOCK_SIZE: tl.constexpr):
    # Single flat Triton kernel for y = tan(repeat_interleave(x, r, dim)).
    # total is the number of output elements (x.numel() * r).  For each output
    # element o, the source element index is s = o // (r*m) (integer index
    # division, exact for float32 sizes).  tan is realised as sin/cos via tl ops.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    src = offs // (r * m)
    xv = tl.load(x_ptr + src, mask=mask, other=0.0)
    tl.store(y_ptr + offs, tl.sin(xv) / tl.cos(xv), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        r = int(self.repeat_interleave_values)
        d = int(self.repeat_interleave_dim)
        shp = x.shape
        m = 1
        for i in range(d + 1, x.ndim):
            m = m * shp[i]
        out_shape = list(shp)
        out_shape[d] = shp[d] * r
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = x.numel() * r
        _ri_tan_flat[(triton.cdiv(total, 1024),)](x, out, r, m, total, BLOCK_SIZE=1024)
        return out
