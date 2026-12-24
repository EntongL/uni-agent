import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rep_tan_kernel(X, Out,
                    R, RINV, DIM, RANK,
                    NELEM,
                    # RANK2
                    IN_S1, OUT_S0,
                    # RANK3
                    IN_S2, IN_S1_3, IN_S0_3, OUT_S0_3, OUT_S1_3, OUT_S2_3,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NELEM
    i = offs

    if RANK == 1:
        lin = i * RINV
    elif RANK == 2:
        # in 2D row-major (IN_S1=1, IN_S0=N); out row-major (OUT_S0=ON)
        om = i // OUT_S0
        on = i - om * OUT_S0
        if DIM == 0:
            m = om * RINV
            n = on
        else:
            m = om
            n = on * RINV
        lin = m * IN_S0 + n * IN_S1
    else:
        # RANK == 3, fully generic
        om = i // OUT_S0_3
        t1 = i - om * OUT_S0_3
        on = t1 // OUT_S1_3
        ok = t1 - on * OUT_S1_3
        m = om * (RINV if DIM == 0 else 1.0)
        n = on * (RINV if DIM == 1 else 1.0)
        k = ok * (RINV if DIM == 2 else 1.0)
        lin = m * IN_S2 + n * IN_S1_3 + k * IN_S0_3

    v = tl.load(X + lin, mask=mask)
    v = tl.tan(v)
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

        # row-major strides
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

        if RANK == 1:
            _rep_tan_kernel[grid](x, out, R, RINV, D, RANK, NELEM,
                                  0, 0, 0, 0, 0, 0, 0, 0, BLOCK=BLOCK)
        elif RANK == 2:
            _rep_tan_kernel[grid](x, out, R, RINV, D, RANK, NELEM,
                                  in_st[1], out_st[0],
                                  0, 0, 0, 0, 0, 0, BLOCK=BLOCK)
        else:
            _rep_tan_kernel[grid](x, out, R, RINV, D, RANK, NELEM,
                                  0, 0,
                                  in_st[0], in_st[1], in_st[2],
                                  out_st[0], out_st[1], out_st[2],
                                  BLOCK=BLOCK)
        return out


def get_inputs():
    x = torch.tensor([1, 2, 3], dtype=torch.float32)
    return [x]


def get_init_inputs():
    return [3, 0]
