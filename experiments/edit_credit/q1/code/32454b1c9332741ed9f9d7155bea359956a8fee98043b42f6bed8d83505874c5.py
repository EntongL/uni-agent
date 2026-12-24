import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zero_pad_ln_kernel(
    X, Wt, Bs, Out,
    B, C, H, W,
    pad_top, pad_bottom, pad_left, pad_right,
    eps,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    Hp = H + pad_top + pad_bottom
    Wp = W + pad_left + pad_right

    # output pixel (pid_h, pid_w) maps to input pixel (h_src, w_src)
    h_src = pid_h - pad_top
    w_src = pid_w - pad_left
    interior = (h_src >= 0) & (h_src < H) & (w_src >= 0) & (w_src < W)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    # load x[b, c', h_src, w_src] for all c' in [0, C)
    base = X + ((pid_b * C + offs_c) * H + h_src) * W + w_src
    vals = tl.load(base, mask=c_mask & interior, other=0.0)

    # masked reductions over exactly C valid channels
    sum_x = tl.sum(tl.where(c_mask, vals, 0.0))
    mean = sum_x / C

    centered = vals - mean
    centered = tl.where(c_mask, centered, 0.0)
    var = tl.sum(centered * centered) / C
    rstd = 1.0 / tl.sqrt(var + eps)

    wt = tl.load(Wt + offs_c, mask=c_mask, other=0.0)
    bs = tl.load(Bs + offs_c, mask=c_mask, other=0.0)

    normed = centered * rstd * wt + bs
    normed = tl.where(c_mask, normed, 0.0)
    normed = tl.where(interior, normed, 0.0)

    # store out[b, c', pid_h, pid_w]
    out_base = Out + ((pid_b * C + offs_c) * Hp + pid_h) * Wp + pid_w
    tl.store(out_base, normed, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.pad_left, self.pad_right, self.pad_top, self.pad_bottom = padding
        self.layer_norm = nn.LayerNorm(num_channels)
        self._eps = 1e-5
        self._block_c = triton.next_power_of_2(num_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        Hp = H + self.pad_top + self.pad_bottom
        Wp = W + self.pad_left + self.pad_right

        out = torch.empty((B, C, Hp, Wp), device=x.device, dtype=x.dtype)

        grid = (B, Hp, Wp)
        _zero_pad_ln_kernel[grid](
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            out,
            B, C, H, W,
            self.pad_top, self.pad_bottom, self.pad_left, self.pad_right,
            self._eps,
            self._block_c,
        )
        return out
