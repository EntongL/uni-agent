import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_layer_norm_kernel(
    Xp, Wp, Bp, Op,
    B, C, H, W,
    C_pad, H_pad, W_pad,
    left, right, top, bottom,
    eps,
):
    pid = tl.program_id(0)
    # one program per output (B, h, w)
    b = pid // (H_pad * W_pad)
    rem = pid % (H_pad * W_pad)
    h = rem // W_pad
    w = rem % W_pad

    h_in = h - top
    w_in = w - left

    x_base = Xp + (b * C + h_in * W + w_in) * C
    o_base = Op + (b * C_pad + h * W_pad + w) * C_pad

    offs_c = tl.arange(0, 32)
    cmask = offs_c < C

    # load original (non-padded) C values; 0 for padded channels
    x_vals = tl.load(x_base + offs_c, mask=cmask, other=0.0).to(tl.float32)
    is_pad = (h_in < 0) | (h_in >= H) | (w_in < 0) | (w_in >= W)
    x_vals = tl.where(is_pad, 0.0, x_vals)

    # LayerNorm statistics over the C axis.  Padding contributes 0 to both
    # sum and sum-of-squares, so this equals LayerNorm of the padded vector.
    s = tl.sum(x_vals, 0)
    sq = tl.sum(x_vals * x_vals, 0)
    mean = s / C
    var = sq / C - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    wv = tl.load(Wp + offs_c, mask=cmask, other=0.0).to(tl.float32)
    bv = tl.load(Bp + offs_c, mask=cmask, other=0.0).to(tl.float32)
    out = (x_vals - mean) * rstd * wv + bv

    o_mask = cmask & ((h >= 0) & (h < H_pad) & (w >= 0) & (w < W_pad))
    tl.store(o_base + offs_c, out, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        # ZeroPad2d(left, right, top, bottom)  -> (1, 2, 1, 2)
        self.left, self.right, self.top, self.bottom = padding
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = 1e-5

    def forward(self, x):
        B, C, H, W = x.shape
        left, right, top, bottom = self.left, self.right, self.top, self.bottom
        C_pad = C
        H_pad = H + top + bottom
        W_pad = W + left + right

        out = torch.empty((B, C_pad, H_pad, W_pad), dtype=x.dtype, device=x.device)

        x = x.contiguous()
        w = self.weight.contiguous()
        b = self.bias.contiguous()

        grid = (B * H_pad * W_pad,)
        _zero_pad_layer_norm_kernel[grid](
            x, w, b, out,
            B, C, H, W,
            C_pad, H_pad, W_pad,
            left, right, top, bottom,
            self.eps,
        )
        return out
