import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H_out, W_out,
    ph_top, ph_left,
    SPATIAL,
    BLOCK_SIZE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    b = pid_bc // C
    c = pid_bc % C

    offs = tl.arange(0, BLOCK_SIZE)
    kmask = offs < SPATIAL
    k = offs
    r = k // W_out
    col = k % W_out

    src_base = ((b * C + c) * H + (r - ph_top)) * W + (col - ph_left)

    in_h = (r >= ph_top) & (r < ph_top + H)
    in_w = (col >= ph_left) & (col < ph_left + W)
    inb = in_h & in_w & kmask

    val = tl.load(x_ptr + src_base, mask=inb, other=0.0)
    out_base = ((b * C + c) * H_out + r) * W_out + col
    tl.store(out_ptr + out_base, val, mask=kmask)


@triton.jit
def _layer_norm_kernel(
    x_ptr, out_ptr, w_ptr, b_ptr,
    B, C,
    C2,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C2

    base = (b * C + c) * C2
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0)

    x_f = tl.where(mask, x, 0.0)
    mean = tl.sum(x_f) / C2
    xc = tl.where(mask, x_f - mean, 0.0)
    var = tl.sum(xc * xc) / C2
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd

    gamma = tl.load(w_ptr + c)
    beta = tl.load(b_ptr + c)
    y = y * gamma + beta
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(num_channels))
        self.register_buffer("bias", torch.zeros(num_channels))

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        ph_top, ph_left, ph_right, ph_bottom = self.padding
        H_out = H + ph_top + ph_bottom
        W_out = W + ph_left + ph_right
        SPATIAL = H_out * W_out

        padded = torch.empty((B, C, H_out, W_out), device=x.device, dtype=x.dtype)
        grid1 = (B * C,)
        _zero_pad_kernel[grid1](
            x, padded,
            B, C, H, W, H_out, W_out,
            ph_top, ph_left,
            SPATIAL,
            BLOCK_SIZE=triton.next_power_of_2(SPATIAL),
        )

        out = torch.empty_like(padded)
        grid2 = (B, C)
        _layer_norm_kernel[grid2](
            padded, out, self.weight, self.bias,
            B, C,
            SPATIAL, self.eps,
            BLOCK_SIZE=triton.next_power_of_2(SPATIAL),
        )

        return out
