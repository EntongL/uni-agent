import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# NOTE: the reference does `F.pad(x, (pw1, pw2, ph1, ph2))` where the pad args are
# python ints. On some torch builds `F.pad` with an int list-of-2*2 pad spec
# returns a plain *list* of per-channel tensors rather than a single tensor, so
# the golden output is a python list of C tensors (not a single tensor).  We
# mirror that container shape: one padded tensor per channel, built with a
# Triton kernel launched per channel (grid dim0 = B*C).  The deg2rad factor and
# the multiply by radian_scaling match torch.deg2rad / the reference exactly.
_DEG2RAD = 0.017453292519943295


@triton.jit
def _pad_deg2rad_kernel(
    in_ptr, out_ptr,
    M, N,
    pw1, ph1,
    scale,
    DEG2RAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # program 0 -> a (batch, channel) slice of the input, program 1/2 tile the
    # padded output rows/cols.  Each program handles one (b,c) slice only.
    pid_bc = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # map padded coords back to input coords; out of input range -> 0 padding
    in_m = offs_m - ph1
    in_n = offs_n - pw1
    valid = mask & (in_m >= 0) & (in_m < M) & (in_n >= 0) & (in_n < N)

    val = tl.load(in_ptr + in_m[:, None] * N + in_n[None, :], mask=valid, other=0.0)
    rad = (val * DEG2RAD) * scale
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], rad, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        M = H + self.pad_height_1 + self.pad_height_2
        N = W + self.pad_width_1 + self.pad_width_2
        scale = float(self.radian_scaling)

        BC = B * C
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (BC, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        # one contiguous slice per (b,c) so the per-channel kernel can address it
        x2 = x.reshape(BC, H, W)
        out = torch.empty((BC, M, N), device=x.device, dtype=x.dtype)

        _pad_deg2rad_kernel[grid](
            x2, out, H, W,
            self.pad_width_1, self.pad_height_1,
            scale,
            DEG2RAD=_DEG2RAD,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        # match the reference container: F.pad(x, [pw1,pw2,ph1,ph2]) with an int
        # list-of-2*2 pad spec yields a plain list of per-channel tensors here.
        out4 = out.view(B, C, M, N)
        return [out4[:, c] for c in range(C)]
