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

    r2 = r23 // R3
    r3 = r23 % R3

    if CUMDIM == 0:
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = R1 * R23
        N = R0
    elif CUMDIM == 1:
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = R23
        N = R1
    elif CUMDIM == 2:
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = R3
        N = R2
    else:
        out_base = (r0 * R1 + r1) * R23 + r23
        stride_out = 1
        N = R3

    offs = tl.arange(0, BLOCK)
    m = offs < N

    # fixed (non-cumsum) output coords
    fx0 = tl.where(CUMDIM == 0, 0, r0)
    fx1 = tl.where(CUMDIM == 1, 0, r1)
    fx2 = tl.where(CUMDIM == 2, 0, r2)
    fx3 = tl.where(CUMDIM == 3, 0, r3)

    # output row-base index using fixed coords
    out_row_base = ((fx0 * R1 + fx1) * R2 + fx2) * R3 + fx3

    # cumsum axis stride in output tensor
    if CUMDIM == 0:
        out_axis_stride = R1 * R23
    elif CUMDIM == 1:
        out_axis_stride = R23
    elif CUMDIM == 2:
        out_axis_stride = R3
    else:
        out_axis_stride = 1

    # ---- source fixed coords and axis stride (apply repeat_interleave) ----
    sf0 = fx0
    sf1 = fx1
    sf2 = fx2
    sf3 = fx3
    if REPEAT_DIM == 0:
        sf0 = fx0 // repeats
    elif REPEAT_DIM == 1:
        sf1 = fx1 // repeats
    elif REPEAT_DIM == 2:
        sf2 = fx2 // repeats
    else:
        sf3 = fx3 // repeats

    src_row_base = ((sf0 * S1 + sf1) * S2 + sf2) * S3 + sf3
    if REPEAT_DIM == 0:
        src_axis_stride = S1 * S2 * S3
    elif REPEAT_DIM == 1:
        src_axis_stride = S2 * S3
    elif REPEAT_DIM == 2:
        src_axis_stride = S3
    else:
        src_axis_stride = 1

    # scalar sequential prefix scan along the cumsum axis
    acc = 0.0
    for k in range(0, N):
        if CUMDIM == 0:
            a0 = k
            a1 = r1
            a2 = r2
            a3 = r3
        elif CUMDIM == 1:
            a0 = r0
            a1 = k
            a2 = r2
            a3 = r3
        elif CUMDIM == 2:
            a0 = r0
            a1 = r1
            a2 = k
            a3 = r3
        else:
            a0 = r0
            a1 = r1
            a2 = r2
            a3 = k

        if REPEAT_DIM == 0:
            q0 = a0 // repeats
            q1 = a1
            q2 = a2
            q3 = a3
        elif REPEAT_DIM == 1:
            q0 = a0
            q1 = a1 // repeats
            q2 = a2
            q3 = a3
        elif REPEAT_DIM == 2:
            q0 = a0
            q1 = a1
            q2 = a2 // repeats
            q3 = a3
        else:
            q0 = a0
            q1 = a1
            q2 = a2
            q3 = a3 // repeats

        sidx = ((q0 * S1 + q1) * S2 + q2) * S3 + q3
        v = tl.load(X + sidx)
        acc = acc + v
        tl.store(OUT + k * out_axis_stride + out_row_base, acc)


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

        grid = (R0, R1, R23)

        _repeat_interleave_cumsum_kernel[grid](
            x, out,
            S0, S1, S2, S3,
            R0, R1, R2, R3,
            R23,
            self.repeats,
            self.cumul_exclusive,
            self.cumulative_dims,
            BLOCK=256,
        )
        return out
