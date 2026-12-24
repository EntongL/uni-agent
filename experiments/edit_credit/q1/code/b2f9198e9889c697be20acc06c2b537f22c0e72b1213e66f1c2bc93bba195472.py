import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rep_tan_kernel(X, Out, R, RINV, DIM, NELEM,
                    IN_S0, IN_S1, IN_S2,
                    OUT_S0, OUT_S1, OUT_S2,
                    RANK: tl.constexpr,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NELEM
    i = offs

    if RANK == 1:
        # contiguous 1-D; out[k] = tan(x[k*R])
        src = offs * R
        v = tl.load(X + src, mask=mask)
        s = libdevice.sin(v)
        c = libdevice.cos(v)
        v = s / c
        tl.store(Out + i, v, mask=mask)
    elif RANK == 2:
        # row-major: IN_S0 = N (stride of axis0), IN_S1 = 1
        #           OUT_S0 = ON (stride of axis0), OUT_S1 = 1
        om = i // OUT_S0
        on = i - om * OUT_S0
        m = tl.where(DIM == 0, om * RINV, om)
        n = tl.where(DIM == 0, on, on * RINV)
        lin = m * IN_S0 + n * IN_S1
        v = tl.load(X + lin, mask=mask)
        s = libdevice.sin(v)
        c = libdevice.cos(v)
        v = s / c
        tl.store(Out + i, v, mask=mask)
    else:
        # RANK == 3, generic.
        o0 = i // OUT_S0
        r1 = i - o0 * OUT_S0
        o1 = r1 // OUT_S1
        o2 = r1 - o1 * OUT_S1
        c0 = tl.where(DIM == 0, o0 * RINV, o0)
        c1 = tl.where(DIM == 1, o1 * RINV, o1)
        c2 = tl.where(DIM == 2, o2 * RINV, o2)
        lin = c0 * IN_S0 + c1 * IN_S1 + c2 * IN_S2
        v = tl.load(X + lin, mask=mask)
        s = libdevice.sin(v)
        c = libdevice.cos(v)
        v = s / c
        tl.store(Out + i, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        R = self.repeat_interleave_values
        D = self.repeat_interleave_dim
        RANK = x.ndim
        RINV = 1.0 / R

        shape = list(x.shape)
        shape[D] = shape[D] * R
        out_shape = tuple(shape)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        def strides(shp):
            st = [1] * len(shp)
            for d in range(len(shp) - 2, -1, -1):
                st[d] = st[d + 1] * shp[d + 1]
            return st

        def pad(st, n):
            while len(st) < n:
                st = [1] + st
            return st[:n]

        in_st = pad(strides(list(x.shape)), 3)
        out_st = pad(strides(out_shape), 3)

        NELEM = out.numel()
        BLOCK = 1024
        grid = ((NELEM + BLOCK - 1) // BLOCK,)

        _rep_tan_kernel[grid](x, out, R, RINV, D, NELEM,
                              in_st[0], in_st[1], in_st[2],
                              out_st[0], out_st[1], out_st[2],
                              RANK=RANK, BLOCK=BLOCK)
        return out


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [3, 0]
