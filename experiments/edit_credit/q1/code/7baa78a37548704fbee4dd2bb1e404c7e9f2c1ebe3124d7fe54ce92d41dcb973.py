import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_kernel(
    X, Y,
    C, H, W, Hs, Ws, S,
    NH, NW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_t = tl.program_id(2)

    x_base = X + (pid_b * C + pid_c) * (H * W)
    y_base = Y + pid_b * (C * Hs * Ws) + pid_c * (Hs * Ws)

    for t in tl.range(pid_t, NH * NW, tl.num_programs(2)):
        ph = t // NW
        pw = t % NW

        off_h = ph * BLOCK_H + tl.arange(0, BLOCK_H)
        off_w = pw * BLOCK_W + tl.arange(0, BLOCK_W)

        mask_h = off_h < Hs
        mask_w = off_w < Ws
        mask = mask_h[:, None] & mask_w[None, :]

        src_h = (off_h * H + Hs // 2) // Hs
        src_w = (off_w * W + Ws // 2) // Ws

        base = x_base + src_h[:, None] * W + src_w[None, :]
        x = tl.load(base, mask=mask)

        y_off = off_h[:, None] * Ws + off_w[None, :]
        tl.store(y_base + y_off, -x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H, W = x.shape
        S = self.scale_factor
        Hs = H * S
        Ws = W * S

        out = torch.empty((B, C, Hs, Ws), device=x.device, dtype=x.dtype)

        x2d = x.contiguous()
        y2d = out.contiguous()

        BLOCK_H = 16
        BLOCK_W = 16
        NH = triton.cdiv(Hs, BLOCK_H)
        NW = triton.cdiv(Ws, BLOCK_W)

        grid = (B, C, NH * NW)
        _upsample_neg_kernel[grid](
            x2d, y2d,
            C, H, W, Hs, Ws, S,
            NH, NW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
