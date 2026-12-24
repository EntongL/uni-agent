import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _rep_tan_kernel(X, Out, R, RINV, DIM, RANK, NELEM,
                    IN_S0, IN_S1, IN_S2,
                    OUT_S0, OUT_S1, OUT_S2,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NELEM
    i = offs

    if RANK == 1:
        # x is contiguous 1-D; out[k] = tan(x[k*R])
        src = offs * R
        v = tl.load(X + src, mask=mask)
        v = libdevice.tan(v)
        tl.store(Out + i, v, mask=mask)
    elif RANK == 2:
        # in row-major (IN_S0=N, IN_S1=1); out row-major (OUT_S0=ON, OUT_S1=1)
        om = i // OUT_S0
        on = i - om * OUT_S0
        m = tl.where(DIM == 0, om * RINV, om)
        n = tl.where(DIM == 0, on, on * RINV)
        lin = m * IN_S0 + n * IN_S1
        v = tl.load(X + lin, mask=mask)
        v = libdevice.tan(v)
        tl.store(Out + i, v, mask=mask)
    else:
        # RANK == 3, generic
        om = i // OUT_S2
        t1 = i - om * OUT_S2
        on = t1 // OUT_S1
        ok = t1 - on * OUT_S1
        m = tl.where(DIM == 0, om * RINV, om)
        n = tl.where(DIM == 1, on * RINV, on)
        k = tl.where(DIM == 2, ok * RINV, ok)
        lin = m * IN_S2 + n * IN_S1 + k * IN_S0
        v = tl.load(X + lin, mask=mask)
        v = libdevice.tan(v)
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

        in_st = strides(list(x.shape))
        out_st = strides(out_shape)

        NELEM = out.numel()
        BLOCK = 1024
        grid = ((NELEM + BLOCK - 1) // BLOCK,)

        _rep_tan_kernel[grid](x, out, R, RINV, D, RANK, NELEM,
                              in_st[0], in_st[1], in_st[2],
                              out_st[0], out_st[1], out_st[2],
                              BLOCK=BLOCK)
        return out


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [3, 0]
