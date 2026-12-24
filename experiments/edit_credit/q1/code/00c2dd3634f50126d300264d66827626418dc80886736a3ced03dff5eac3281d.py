import torch
import torch.nn as nn
import triton
import triton.language as tl


# Fused ZeroPad2d -> LayerNorm.
#
# Reference (reference.py):
#   x = self.padding(x)            # ZeroPad2d: 0 outside the spatial border
#   x = x.transpose(1, -1)         # [B, H_pad, W_pad, C]
#   x = self.layer_norm(x)         # LayerNorm over the last (C) dim, eps=1e-5
#   x = x.transpose(1, -1)
#
# The fused kernel writes each output spatial cell (b, h, w) directly.
#   * Interior cell (valid input coord): x_vals = original channel values.
#   * Boundary cell (outside the input border): x_vals = 0 (ZeroPad2d).
# LayerNorm statistics are computed over the C axis.  The zero-padded channels
# contribute 0 to sum and 0 to sum-of-squares, so the resulting mean/variance
# are exactly those of the padded vector.  The per-element transform
# (x - mean) * rstd * weight + bias reproduces the reference, including the
# boundary rows where the output equals bias.
#
# All arithmetic is float32, matching the reference's fp32 get_inputs and the
# fp32 LayerNorm statistics.


@triton.jit
def _zero_pad_layer_norm_kernel(
    Xp, Wp, Bp, Op,
    B, C, H, W,
    C_pad, H_pad, W_pad,
    left, right, top, bottom,
    eps,
):
    pid = tl.program_id(0)
    # one program per output spatial cell (b, h, w)
    b = pid // (H_pad * W_pad)
    rem = pid % (H_pad * W_pad)
    h = rem // W_pad
    w = rem % W_pad

    h_in = h - top
    w_in = w - left

    # original tensor is [B, C, H, W]; element (b, c, h_in, w_in) lives at
    # offset (b*C + h_in*W + w_in)*C + c
    x_base = Xp + (b * C + h_in * W + w_in) * C
    o_base = Op + (b * C_pad + h * W_pad + w) * C_pad

    offs_c = tl.arange(0, 32)
    cmask = offs_c < C

    # load original channel values; mask out-of-bounds (boundary cell) to 0.
    # A boundary cell reads no input and yields the all-zero padded vector.
    inb = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)
    x_vals = tl.load(x_base + offs_c, mask=cmask & inb, other=0.0).to(tl.float32)

    # LayerNorm statistics over the C axis (padded channels are 0).
    s = tl.sum(x_vals, 0)
    sq = tl.sum(x_vals * x_vals, 0)
    mean = s / C
    var = sq / C - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    wv = tl.load(Wp + offs_c, mask=cmask, other=0.0).to(tl.float32)
    bv = tl.load(Bp + offs_c, mask=cmask, other=0.0).to(tl.float32)
    out = (x_vals - mean) * rstd * wv + bv

    tl.store(o_base + offs_c, out, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        # ZeroPad2d(left, right, top, bottom)  ->  (1, 2, 1, 2)
        self.left, self.right, self.top, self.bottom = padding
        self.weight = nn.Parameter(torch.ones(num_channels, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(num_channels, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x):
        B, C, H, W = x.shape
        left, right, top, bottom = self.left, self.right, self.top, self.bottom
        C_pad = C
        H_pad = H + top + bottom
        W_pad = W + left + right

        out = torch.empty(
            (B, C_pad, H_pad, W_pad), dtype=x.dtype, device=x.device
        )
        _zero_pad_layer_norm_kernel[(B * H_pad * W_pad,)](
            x,
            self.weight,
            self.bias,
            out,
            B, C, H, W,
            C_pad, H_pad, W_pad,
            left, right, top, bottom,
            self.eps,
        )
        return out
