import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    X, OUT,
    H, W,
    P_L, P_R, P_T, P_B,
    WEIGHT, BIAS, EPS,
    C: tl.constexpr,
):
    # one program per output pixel (n, h, w); reduce over the C channel axis.
    n = tl.program_id(0)
    h = tl.program_id(1)
    w = tl.program_id(2)

    c = tl.arange(0, C)

    # interior channel source: in_h = h - P_T (row), in_w = w - P_L (col)
    in_h = h - P_T
    in_w = w - P_L
    is_int = (in_h >= 0) & (in_h < H) & (in_w >= 0) & (in_w < W)

    base_in = (n * C + c) * (H * W) + in_h * W + in_w
    val = tl.load(X + base_in, mask=is_int, other=0.0)
    x = tl.where(is_int, val, 0.0)

    # LayerNorm reduces over the channel axis (C); C is static so unbiased == biased.
    mean = tl.sum(x, axis=0) / C
    d = x - mean
    var = tl.sum(d * d, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + EPS)

    wt = tl.load(WEIGHT + c)
    bs = tl.load(BIAS + c)
    y = (x - mean) * rstd * wt + bs

    base_out = (n * C + c) * ((H + P_T + P_B) * (W + P_L + P_R)) + h * (W + P_L + P_R) + w
    tl.store(OUT + base_out, y)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self._C = int(num_channels)
        self._pad = tuple(int(p) for p in padding)

    def forward(self, x):
        x = x.contiguous()
        n, c, h, w = x.shape
        p_l, p_r, p_t, p_b = self._pad
        out_h = h + p_t + p_b
        out_w = w + p_l + p_r
        out = torch.empty((n, c, out_h, out_w), device=x.device, dtype=x.dtype)

        eps = float(self.layer_norm.eps)
        weight = self.layer_norm.weight.contiguous()
        bias = self.layer_norm.bias.contiguous()

        grid = (n, out_h, out_w)
        _zeropad_ln_kernel[grid](
            x, out,
            h, w,
            p_l, p_r, p_t, p_b,
            weight, bias, eps,
            C=self._C,
        )
        return out
