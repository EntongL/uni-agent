import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(
    in_ptr,
    out_ptr,
    M, N,
    pw1, ph1, pw2, ph2,
    scale,
    DEG2RAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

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
        out = torch.empty((B, C, M, N), device=x.device, dtype=x.dtype)

        BC = B * C
        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        in_ptr = x.view(BC, H, W)
        out_ptr = out.view(BC, M, N)
        _pad_deg2rad_kernel[grid](
            in_ptr, out_ptr, H, W,
            self.pad_width_1, self.pad_height_1, self.pad_width_2, self.pad_height_2,
            self.radian_scaling,
            DEG2RAD=0.017453292519943295,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
