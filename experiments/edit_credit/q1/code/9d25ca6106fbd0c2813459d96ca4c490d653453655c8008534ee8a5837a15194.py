import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference: pad(pw1 left, pw2 right, ph1 top, ph2 bottom) with 0 -> deg2rad ->
# * radian_scaling.  deg2rad factor = pi/180 (torch.deg2rad).  out[m,n] =
# deg2rad(in[m-ph1, n-pw1]) * scale, with in=0 outside [0,H)x[0,W).
_DEG2RAD = math.pi / 180.0


@triton.jit
def _pad_deg2rad_kernel(
    in_ptr, out_ptr,
    H, W, M, N,
    pw1, ph1,
    scale,
    DEG2RAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # program 0 -> a (b,c) slice, program 1 -> row tile, program 2 -> col tile.
    pid_bc = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    in_m = offs_m - ph1
    in_n = offs_n - pw1
    valid = mask & (in_m >= 0) & (in_m < H) & (in_n >= 0) & (in_n < W)

    val = tl.load(in_ptr + pid_bc * (H * W) + in_m[:, None] * W + in_n[None, :],
                  mask=valid, other=0.0)
    rad = (val * DEG2RAD) * scale
    tl.store(out_ptr + pid_bc * (M * N) + offs_m[:, None] * N + offs_n[None, :],
             rad, mask=mask)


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
        pw1, ph1 = self.pad_width_1, self.pad_height_1
        M = H + ph1 + self.pad_height_2
        N = W + pw1 + self.pad_width_2
        scale = float(self.radian_scaling)

        BC = B * C
        BLOCK_M = 32
        BLOCK_N = 64
        grid = (BC, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        x2 = x.reshape(BC, H, W)
        out = torch.empty((BC, M, N), device=x.device, dtype=x.dtype)

        _pad_deg2rad_kernel[grid](
            x2, out, H, W, M, N, pw1, ph1, scale,
            DEG2RAD=_DEG2RAD,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )

        return out.view(B, C, M, N)
