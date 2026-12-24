import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  H, W, pl, pr, pt, pb, eps):
    # Each program handles one output element
    # out is (N, C, Hp, Wp), we flatten and use 1D indexing
    # x is (N, C, H, W)
    # C = 3, Hp = H+pt+pb, Wp = W+pl+pr
    # For output element at flat index i:
    #   n = i // (C * Hp * Wp)
    #   rem = i % (C * Hp * Wp)
    #   c = rem // (Hp * Wp)
    #   sp = rem % (Hp * Wp)
    #   hp = sp // Wp
    #   wp = sp % Wp
    #
    # But we need all 3 channel values for LayerNorm, so we need to
    # process all 3 channels for the same (n, hp, wp) together.
    #
    # Instead, let's use a 2D grid: (N*Hp*Wp, 3) won't work well.
    # Let's use grid (N*Hp*Wp,) and handle all 3 channels in each program.

    pid = tl.program_id(0)
    # C is always 3 for this problem
    C = 3
    Hp = H + pt + pb
    Wp = W + pl + pr
    spatial = Hp * Wp

    n = pid // spatial
    rem = pid % spatial
    hp = rem // Wp
    wp = rem % Wp

    ih = hp - pt
    iw = wp - pl

    # Load the 3 channel values
    # x[n, c, ih, iw] for c=0,1,2
    # Flat index: n*C*H*W + c*H*W + ih*W + iw
    base_in = n * 3 * H * W + ih * W + iw

    # Check bounds
    valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    # Load 3 values manually to avoid tl.arange issues
    x0 = tl.load(x_ptr + base_in + 0 * H * W) if valid else 0.0
    x1 = tl.load(x_ptr + base_in + 1 * H * W) if valid else 0.0
    x2 = tl.load(x_ptr + base_in + 2 * H * W) if valid else 0.0

    # LayerNorm over 3 values
    mean = (x0 + x1 + x2) / 3.0
    d0 = x0 - mean
    d1 = x1 - mean
    d2 = x2 - mean
    var = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0
    inv_std = 1.0 / tl.sqrt(var + eps)

    y0 = d0 * inv_std
    y1 = d1 * inv_std
    y2 = d2 * inv_std

    # Load weight and bias
    w0 = tl.load(w_ptr + 0)
    w1 = tl.load(w_ptr + 1)
    w2 = tl.load(w_ptr + 2)
    b0 = tl.load(b_ptr + 0)
    b1 = tl.load(b_ptr + 1)
    b2 = tl.load(b_ptr + 2)

    r0 = y0 * w0 + b0
    r1 = y1 * w1 + b1
    r2 = y2 * w2 + b2

    # Store to output
    # out[n, c, hp, wp], flat: n*C*Hp*Wp + c*Hp*Wp + hp*Wp + wp
    base_out = n * 3 * Hp * Wp + hp * Wp + wp
    tl.store(out_ptr + base_out + 0 * Hp * Wp, r0)
    tl.store(out_ptr + base_out + 1 * Hp * Wp, r1)
    tl.store(out_ptr + base_out + 2 * Hp * Wp, r2)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.layer_norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        N, C, H, W = x.shape
        pl, pr, pt, pb = self.padding
        Hp = H + pt + pb
        Wp = W + pl + pr
        out = torch.zeros((N, C, Hp, Wp), dtype=x.dtype, device=x.device)

        total = N * Hp * Wp
        grid = (total,)
        _fused_kernel[grid](
            x, self.layer_norm.weight, self.layer_norm.bias, out,
            H, W, pl, pr, pt, pb, self.layer_norm.eps,
        )
        return out
