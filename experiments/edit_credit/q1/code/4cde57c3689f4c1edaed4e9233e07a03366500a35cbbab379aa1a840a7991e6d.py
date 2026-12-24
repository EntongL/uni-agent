import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_maxpool2d_kernel(X, Out,
                               B, C, H, W,
                               BM: tl.constexpr, BN: tl.constexpr):
    # each program handles a tile of output spatial positions for one (b,c)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_bc = tl.program_id(2)

    b = pid_bc // C
    c = pid_bc % C

    Hout = H // 2
    Wout = W // 2

    # output tile indices
    offs_m = pid_m * BM + tl.arange(0, BM)  # over Hout
    offs_n = pid_n * BN + tl.arange(0, BN)  # over Wout

    mask_m = offs_m < Hout
    mask_n = offs_n < Wout
    mask2d = mask_m[:, None] & mask_n[None, :]

    # input positions: 2x2 block
    # base pointer for this (b,c)
    x_base = X + (b * C + c) * H * W

    # row0: 2*offs_m, col 2*offs_n and 2*offs_n+1
    r0 = 2 * offs_m
    r1 = 2 * offs_m + 1
    c0 = 2 * offs_n
    c1 = 2 * offs_n + 1

    # load 4 values
    v00 = tl.load(x_base + r0[:, None] * W + c0[None, :], mask=mask2d, other=float('-inf'))
    v01 = tl.load(x_base + r0[:, None] * W + c1[None, :], mask=mask2d, other=float('-inf'))
    v10 = tl.load(x_base + r1[:, None] * W + c0[None, :], mask=mask2d, other=float('-inf'))
    v11 = tl.load(x_base + r1[:, None] * W + c1[None, :], mask=mask2d, other=float('-inf'))

    # hardtanh clamp to [-1,1]
    v00 = tl.clamp(v00, -1.0, 1.0)
    v01 = tl.clamp(v01, -1.0, 1.0)
    v10 = tl.clamp(v10, -1.0, 1.0)
    v11 = tl.clamp(v11, -1.0, 1.0)

    res = tl.max(tl.max(tl.max(v00, v01), v10), v11)

    out_base = Out + (b * C + c) * (Hout * Wout)
    offs_out = offs_m[:, None] * Wout + offs_n[None, :]
    tl.store(out_base + offs_out, res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2
        out = torch.empty((B, C, Hout, Wout), device=x.device, dtype=x.dtype)

        BM = 32
        BN = 32
        grid = (triton.cdiv(Hout, BM), triton.cdiv(Wout, BN), B * C)
        _hardtanh_maxpool2d_kernel[grid](x, out, B, C, H, W, BM=BM, BN=BN)
        return out
