import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(
    X,
    OUT,
    S0, S1, S2, S3,
    R0, R1, R2, R3,
    R23,
    repeats,
    CUMDIM,
    REPEAT_DIM,
    BLOCK: tl.constexpr,
):
    r0 = tl.program_id(0)
    r1 = tl.program_id(1)
    r23 = tl.program_id(2)

    # minor-axis (r2,R3,r3) offsets within a row, valid for CUMDIM 0,1,2
    r2 = r23 // R3
    r3 = r23 % R3

    if CUMDIM == 0:
        # cumsum over dim0 ; row coords: r0=v, r1, r2, r3
        m0 = r0
        m1 = r1
        m2 = r2
        m3 = r3
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = R1 * R23
        N = R0
    elif CUMDIM == 1:
        # cumsum over dim1 ; row coords: r0, r1=v, r2, r3
        m0 = r0
        m1 = r1
        m2 = r2
        m3 = r3
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = R23
        N = R1
    elif CUMDIM == 2:
        # cumsum over dim2 ; row coords: r0, r1, r2=v, r3
        m0 = r0
        m1 = r1
        m2 = r2
        m3 = r3
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = R3
        N = R2
    else:
        # cumsum over dim3 ; row coords: r0, r1, r2, r3=v
        m0 = r0
        m1 = r1
        m2 = r2
        m3 = r3
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = 1
        N = R3

    offs = tl.arange(0, BLOCK)
    m = offs < N

    # output cumsum-axis coordinate = offs ; other coords fixed at m*
    if CUMDIM == 0:
        oc0 = offs
        oc1 = m1
        oc2 = m2
        oc3 = m3
    elif CUMDIM == 1:
        oc0 = m0
        oc1 = offs
        oc2 = m2
        oc3 = m3
    elif CUMDIM == 2:
        oc0 = m0
        oc1 = m1
        oc2 = offs
        oc3 = m3
    else:
        oc0 = m0
        oc1 = m1
        oc2 = m2
        oc3 = offs

    # source coord: repeat_interleave maps out-axis -> in-axis = oc_axis // repeats
    if REPEAT_DIM == 0:
        sc0 = oc0 // repeats
        sc1 = oc1
        sc2 = oc2
        sc3 = oc3
    elif REPEAT_DIM == 1:
        sc0 = oc0
        sc1 = oc1 // repeats
        sc2 = oc2
        sc3 = oc3
    elif REPEAT_DIM == 2:
        sc0 = oc0
        sc1 = oc1
        sc2 = oc2 // repeats
        sc3 = oc3
    else:
        sc0 = oc0
        sc1 = oc1
        sc2 = oc2
        sc3 = oc3 // repeats

    src_idx = ((sc0 * S1 + sc1) * S2 + sc2) * S3 + sc3
    vals = tl.load(X + src_idx, mask=m, other=0.0)
    c = tl.cumsum(vals, 0)
    tl.store(OUT + offs * stride_out + out_base, c, mask=m)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        src_shape = list(x.shape)
        out_shape = list(src_shape)
        out_shape[self.cumulative_dims] = src_shape[self.cumulative_dims] * self.repeats

        x = x.contiguous()
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        S0, S1, S2, S3 = (list(src_shape) + [1, 1, 1, 1])[:4]
        R0, R1, R2, R3 = (list(out_shape) + [1, 1, 1, 1])[:4]
        R23 = R2 * R3

        BLOCK = max(1, triton.next_power_of_2(max(R0, R1, R2, R3)))
        grid = (R0, R1, R23)

        _repeat_interleave_cumsum_kernel[grid](
            x, out,
            S0, S1, S2, S3,
            R0, R1, R2, R3,
            R23,
            self.repeats,
            self.cumul_exclusive,
            self.cumulative_dims,
            BLOCK=BLOCK,
        )
        return out
