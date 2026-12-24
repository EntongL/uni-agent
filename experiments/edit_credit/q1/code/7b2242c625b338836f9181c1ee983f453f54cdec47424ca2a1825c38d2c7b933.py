import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_zeropad_ln_kernel(
    x_ptr, ln_weight_ptr, ln_bias_ptr, out_ptr,
    N, C, H, W,
    pad_l, pad_r, pad_t, pad_b,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    # Grid: (N * C * ceil(Hp * Wp / BLOCK_SIZE),)
    # Each program processes a block of spatial elements for one (n, c) pair
    # But we need LayerNorm across C for each spatial position...
    #
    # Alternative: Grid is (N * Hp * Wp,) and each program handles one spatial pos
    # loading all C values, computing LN, and storing all C values.
    #
    # Let's use: Grid (N, Hp, Wp) - one program per output spatial position per batch
    n = tl.program_id(0)
    hp = tl.program_id(1)
    wp = tl.program_id(2)

    Hp = H + pad_t + pad_b
    Wp = W + pad_l + pad_r

    # Input position (before padding)
    ih = hp - pad_t
    iw = wp - pad_l
    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    # Load C values from input (or 0 if padded)
    # x is (N, C, H, W) contiguous
    # x[n, c, ih, iw] = x_ptr[n*C*H*W + c*H*W + ih*W + iw]
    c_off = tl.arange(0, 4)
    c_mask = c_off < C

    in_idx = n * C * H * W + c_off * H * W + ih * W + iw
    vals = tl.load(x_ptr + in_idx, mask=c_mask & valid, other=0.0)

    # LayerNorm across C dimension
    mean = tl.sum(vals, axis=0) / C
    diff = vals - mean
    var = tl.sum(diff * diff, axis=0) / C
    inv_std = 1.0 / tl.sqrt(var + eps)
    normed = diff * inv_std

    # Affine
    ln_w = tl.load(ln_weight_ptr + c_off, mask=c_mask, other=1.0)
    ln_b = tl.load(ln_bias_ptr + c_off, mask=c_mask, other=0.0)
    result = normed * ln_w + ln_b

    # Store to output: out[n, c, hp, wp]
    # out is (N, C, Hp, Wp) contiguous
    out_idx = n * C * Hp * Wp + c_off * Hp * Wp + hp * Wp + wp
    tl.store(out_ptr + out_idx, result, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self._padding = padding
        self._num_channels = num_channels

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        pad_l, pad_r, pad_t, pad_b = self._padding
        Hp = H + pad_t + pad_b
        Wp = W + pad_l + pad_r
        out = torch.empty((N, C, Hp, Wp), device=x.device, dtype=x.dtype)

        grid = (N, Hp, Wp)
        _fused_zeropad_ln_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            N, C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            self.layer_norm.eps,
            BLOCK_SIZE=4,
        )
        return out
