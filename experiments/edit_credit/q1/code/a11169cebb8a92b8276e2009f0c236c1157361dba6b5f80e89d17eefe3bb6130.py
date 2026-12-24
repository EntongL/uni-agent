import torch
import triton
import triton.language as tl


@triton.jit
def _triu_avgpool2d_kernel(
    X, OUT,
    H, W, M, N,
    C_in,
    PH: tl.constexpr, PW: tl.constexpr,
    BLOCK_I: tl.constexpr, BLOCK_J: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_i = tl.program_id(2)
    pid_j = tl.program_id(3)

    IH: tl.constexpr = BLOCK_I * PH
    IW: tl.constexpr = BLOCK_J * PW

    h_start = pid_i * BLOCK_I * PH
    w_start = pid_j * BLOCK_J * PW

    h_off = h_start + tl.arange(0, IH)
    w_off = w_start + tl.arange(0, IW)

    # Base pointer for this (b, c) slice: shape (H, W)
    base = X + (pid_b * C_in + pid_c).to(tl.int64) * (H * W)

    # Load (IH, IW) tile from input
    x_tile = tl.load(base + h_off[:, None] * W + w_off[None, :])

    # Apply triu mask: keep element if absolute_w >= absolute_h
    triu_mask = (w_off[None, :] >= h_off[:, None])
    x_tile = tl.where(triu_mask, x_tile, 0.0)

    # Reshape (IH, IW) -> (BLOCK_I, PH, BLOCK_J, PW)
    x_4d = tl.reshape(x_tile, (BLOCK_I, PH, BLOCK_J, PW))

    # Sum over PH (axis=1) then PW (axis=2 after first sum makes it axis 2)
    # (BLOCK_I, PH, BLOCK_J, PW) -> sum axis 1 -> (BLOCK_I, BLOCK_J, PW) -> sum axis 2 -> (BLOCK_I, BLOCK_J)
    x_3d = tl.sum(x_4d, axis=1)
    x_2d = tl.sum(x_3d, axis=2)

    # Divide by pool area
    result = x_2d / (PH * PW)

    # Store to output
    oi = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    oj = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)

    out_base = OUT + (pid_b * C_in + pid_c).to(tl.int64) * (M * N)
    out_ptrs = out_base + oi[:, None] * N + oj[None, :]
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels

    def forward(self, x):
        B, C, H, W = x.shape
        M = N = self.output_channels
        PH = H // M
        PW = W // N

        x = x.contiguous()
        out = torch.empty((B, C, M, N), device=x.device, dtype=x.dtype)

        BLOCK_I = 4
        BLOCK_J = 4

        grid = (B, C, M // BLOCK_I, N // BLOCK_J)

        _triu_avgpool2d_kernel[grid](
            x, out,
            H, W, M, N,
            C,
            PH=PH, PW=PW,
            BLOCK_I=BLOCK_I, BLOCK_J=BLOCK_J,
        )

        return out
