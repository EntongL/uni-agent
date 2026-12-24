import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sigmoid_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    Hout, Wout,
    pad_l, pad_r, pad_t, pad_b,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * Hout * Wout
    mask = offs < total

    # Decompose linear index into (n, c, h, w) in output space.
    w = offs % Wout
    tmp = offs // Wout
    h = tmp % Hout
    tmp = tmp // Hout
    c = tmp % C
    n = tmp // C

    # Map output (h, w) back to input (hi, wi); out-of-range -> padding (0.0).
    hi = h - pad_t
    wi = w - pad_l
    in_mask = mask & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)

    # Input linear index (n, c, hi, wi).
    in_idx = ((n * C + c) * H + hi) * W + wi
    val = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)

    # sigmoid
    y = tl.sigmoid(val)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, pad_size):
        super().__init__()
        self.pad = pad_size
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self.pad
        Hout = H + pad_t + pad_b
        Wout = W + pad_l + pad_r
        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        total = N * C * Hout * Wout
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_sigmoid_kernel[grid](
            x, out,
            N, C, H, W,
            Hout, Wout,
            pad_l, pad_r, pad_t, pad_b,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
