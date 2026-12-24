import torch
import torch.nn as nn
import triton
import triton.language as tl


# 1-D repeat_interleave(values=rep, dim=0) + tan.  out[r*N + i] = tan(x[i]).
# One scalar element per program; every slot of `out` is stored exactly once.
@triton.jit
def _ri_tan_1d(x_ptr, out_ptr, N, rep):
    o = tl.program_id(0)
    i = o % N
    val = tl.load(x_ptr + i)
    y = tl.sin(val) / tl.cos(val)
    tl.store(out_ptr + o, y)


# Generic repeat_interleave(values=rep, dim=dim) + tan, one scalar element per
# program.  out[o] = tan(x[o // rep]) with o = ((j*rep + r)*d + m)*post + n and
# the matching source xo = ((j*d + m)*pre + a)*post + n.
@triton.jit
def _ri_tan_generic(x_ptr, out_ptr, pre, d, post, rep):
    o = tl.program_id(0)
    n = o % post
    tmp = o // post
    m = tmp % d
    a = tmp // d
    j = a // rep
    xo = ((j * d + m) * pre + a) * post + n
    xo = xo // rep
    val = tl.load(x_ptr + xo)
    y = tl.sin(val) / tl.cos(val)
    tl.store(out_ptr + o, y)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        rep = int(self.repeat_interleave_values)
        dim = int(self.repeat_interleave_dim)
        xdim = x.dim()
        x = x.contiguous()

        # 1-D: out[r * N + i] = tan(x[i])  (matches torch.repeat_interleave).
        if xdim == 1:
            N = x.shape[0]
            total = N * rep
            out = torch.zeros((total,), dtype=x.dtype, device=x.device)
            if total > 0:
                _ri_tan_1d[(total,)](x, out, N, rep)
            return out

        dim = dim % xdim
        shape = list(x.shape)
        pre = 1
        for i in range(dim):
            pre *= shape[i]
        d = shape[dim]
        post = 1
        for i in range(dim + 1, xdim):
            post *= shape[i]

        total = x.numel() * rep
        out = torch.zeros(shape[:dim] + [d * rep] + shape[dim + 1:],
                          dtype=x.dtype, device=x.device)
        if total > 0:
            _ri_tan_generic[(total,)](x, out, pre, d, post, rep)
        return out
