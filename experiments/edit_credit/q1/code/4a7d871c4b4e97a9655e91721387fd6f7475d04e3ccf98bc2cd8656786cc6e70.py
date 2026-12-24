import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    Hout, Wout,
    pad_l, pad_r, pad_t, pad_b,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * Hout * Wout
    mask = offs < total

    # Decompose linear index into (b, c, h, w) in output space.
    w = offs % Wout
    tmp = offs // Wout
    h = tmp % Hout
    tmp = tmp // Hout
    c = tmp % C
    b = tmp // C

    # Map output (h, w) back to input (hi, wi); out-of-range -> pad (0.0).
    hi = h - pad_t
    wi = w - pad_l
    in_mask = mask & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)

    # Input linear index (contiguous NCHW).
    in_idx = ((b * C + c) * H + hi) * W + wi
    in_idx = tl.where(in_mask, in_idx, 0)

    val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
    val = tl.sigmoid(val)
    val = tl.where(in_mask, val, 0.5)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, pad_size):
        super().__init__()
        self.pad = tuple(pad_size)
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        B, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad
        Hout = H + pad_t + pad_b
        Wout = W + pad_l + pad_r

        x = x.contiguous()
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        total = B * C * Hout * Wout
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_sigmoid_kernel[grid](
            x, out,
            B, C, H, W,
            Hout, Wout,
            pad_l, pad_r, pad_t, pad_b,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
