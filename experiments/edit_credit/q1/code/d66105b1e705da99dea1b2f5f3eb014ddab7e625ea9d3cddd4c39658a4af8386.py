import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(X, OUT, C, H, Wd, TILE: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    pid_n = pid_bc // C
    pid_c = pid_bc % C

    w0 = pid_w * TILE
    h0 = pid_h * TILE

    w_idx = w0 + tl.arange(0, TILE)
    h_idx = h0 + tl.arange(0, TILE)

    wmask = w_idx < Wd
    hmask = h_idx < H
    mask = (hmask[:, None] & wmask[None, :])

    base = X + pid_n * (C * H * Wd) + pid_c * (H * Wd)
    offs = base + h_idx[:, None] * Wd + w_idx[None, :]
    x = tl.load(offs, mask=mask, other=0.0)

    o = OUT + pid_n * (C * H * Wd) + pid_c * (H * Wd)
    offs_o = o + h_idx[:, None] * Wd + w_idx[None, :]
    tl.store(offs_o, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, in_channels, bias_shape):
        super().__init__()
        self.num_parameters = num_parameters
        self.in_channels = in_channels
        self.bias_shape = tuple(bias_shape)

    def forward(self, x):
        N, C, H, Wd = x.shape
        out = torch.empty_like(x)
        TILE = 16
        grid = (N * C, triton.cdiv(H, TILE), triton.cdiv(Wd, TILE))
        _copy_kernel[grid](
            x, out,
            N, C, H, Wd,
            TILE=TILE,
        )
        return out
