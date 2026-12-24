import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (reference.py):
#   x = ZeroPad2d(padding)(x)          # (N,C,H+pt+pb,W+pl+pr), pad = 0
#   x = x.transpose(1, -1)             # (N, H', W', C)
#   x = LayerNorm(num_channels)(x)     # normalizes the LAST dim = C (per (n,h,w))
#   x = x.transpose(1, -1)             # (N, C, H', W')
# So for every (n,h,w) the 3-channel vector [x(n,c,h,w) for c] is normalized,
# with pad positions contributing 0.0 to that vector (their LN output is
# (0-mean)/sd*w_c + b_c, generally nonzero).
@triton.jit
def _pad_ln_kernel(
    x_ptr, out_ptr, w_ptr, b_ptr,
    pad_l, pad_r, pad_t, pad_b,
    H, W, C,
    BLOCK_PH: tl.constexpr, BLOCK_PW: tl.constexpr, BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0)
    bh = tl.program_id(1)
    bw = tl.program_id(2)

    PH = H + pad_t + pad_b
    PW = W + pad_l + pad_r

    c = tl.arange(0, BLOCK_C)
    h_off = bh * BLOCK_PH + tl.arange(0, BLOCK_PH)
    w_off = bw * BLOCK_PW + tl.arange(0, BLOCK_PW)

    cc = tl.broadcast_to(c[None, None, :], (BLOCK_PH, BLOCK_PW, BLOCK_C))
    hh = tl.broadcast_to(h_off[:, None, None], (BLOCK_PH, BLOCK_PW, BLOCK_C))
    ww = tl.broadcast_to(w_off[None, :, None], (BLOCK_PH, BLOCK_PW, BLOCK_C))

    valid_c = c[None, None, :] < C
    inb = (hh >= pad_t) & (hh < H + pad_t) & (ww >= pad_l) & (ww < W + pad_l) & valid_c
    mask = (hh >= 0) & (hh < PH) & (ww >= 0) & (ww < PW) & valid_c

    base = n * C * H * W + cc * H * W + (hh - pad_t) * W + (ww - pad_l)
    v = tl.load(x_ptr + base, mask=inb, other=0.0)

    # LayerNorm over the C (channel) axis for each (h,w)
    mean = tl.sum(v, 2) / C
    centered = v - mean
    var = tl.sum(centered * centered, 2) / C
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    wn = tl.load(w_ptr + c[None, None, :])
    bn = tl.load(b_ptr + c[None, None, :])
    out = centered * rstd * wn + bn

    obase = n * C * PH * PW + cc * PH * PW + hh * PW + ww
    tl.store(out_ptr + obase, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_channels)
        self.padding = nn.ZeroPad2d(padding)
        self.num_channels = num_channels
        self.padding_tuple = tuple(padding)

    def forward(self, x):
        if not isinstance(x, torch.Tensor) or x.dim() != 4:
            x = self.padding(x)
            x = x.transpose(1, -1)
            x = self.layer_norm(x)
            x = x.transpose(1, -1)
            return x
        C, H, W = x.shape[1], x.shape[2], x.shape[3]
        pl, pr, pt, pb = self.padding_tuple
        PH = H + pt + pb
        PW = W + pl + pr
        out = torch.empty((x.shape[0], C, PH, PW), device=x.device, dtype=x.dtype)
        BLOCK_PH = triton.next_power_of_2(PH)
        BLOCK_PW = triton.next_power_of_2(PW)
        BLOCK_C = triton.next_power_of_2(C)
        _pad_ln_kernel[(x.shape[0], triton.cdiv(PH, BLOCK_PH), triton.cdiv(PW, BLOCK_PW))](
            x, out, self.layer_norm.weight, self.layer_norm.bias,
            pl, pr, pt, pb, H, W, C,
            BLOCK_PH=BLOCK_PH, BLOCK_PW=BLOCK_PW, BLOCK_C=BLOCK_C,
        )
        return out
