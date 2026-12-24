import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest(x_ptr, out_ptr,
                          N, C, H, W, OH, OW, sf_i,
                          BLOCK_W: tl.constexpr):
    """NCHW nearest upsample by integer sf + negation. One program per output row.

    src_h = offs_o // sf_i (integer division) matches torch nn.Upsample(nearest)
    exactly for integer scale factors. Loads source row (contiguous W), negates.
    """
    pid = tl.program_id(0)
    offs_n = pid // (C * OH)
    rem = pid % (C * OH)
    offs_c = rem // OH
    offs_o = rem % OH

    sh = offs_o // sf_i
    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W
    src = x_ptr + ((offs_n * C + offs_c) * H + sh) * W
    dst = out_ptr + ((offs_n * C + offs_c) * OH + offs_o) * OW
    base = tl.load(src + offs_w, mask=mask_w, other=0.0)
    tl.store(dst + offs_w, -base, mask=mask_w)


@triton.jit
def _upsample_neg_bilinear(x_ptr, out_ptr,
                           N, C, H, W, OH, OW, sf,
                           BLOCK_W: tl.constexpr):
    """NCHW bilinear upsample (align_corners=False) + negation. Exact for integer sf.

    src coord g = o/sf - 0.5 (torch convention). One program per output row;
    per-element bilinear over the 2x2 source neighbours.
    """
    pid = tl.program_id(0)
    offs_n = pid // (C * OH)
    rem = pid % (C * OH)
    offs_c = rem // OH
    offs_o = rem % OH

    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < OW

    y = offs_o / sf - 0.5
    x0 = offs_w / sf - 0.5
    fy = tl.floor(y).to(tl.int32)
    fx = tl.floor(x0).to(tl.int32)
    wy = tl.maximum(y - fy, 0.0)
    wx = x0 - fx

    h0 = tl.maximum(fy, 0)
    h1 = tl.minimum(fy + 1, H - 1)
    base0 = x_ptr + (offs_n * C + offs_c) * H * W
    xw0 = tl.maximum(fx, 0)
    xw1 = tl.minimum(fx + 1, W - 1)

    tl00 = tl.load(base0 + h0 * W + xw0, mask=mask_w, other=0.0)
    tl01 = tl.load(base0 + h0 * W + xw1, mask=mask_w, other=0.0)
    tl10 = tl.load(base0 + h1 * W + xw0, mask=mask_w, other=0.0)
    tl11 = tl.load(base0 + h1 * W + xw1, mask=mask_w, other=0.0)

    top = tl00 + (tl01 - tl00) * wx
    bot = tl10 + (tl11 - tl10) * wx
    val = top + (bot - top) * wy
    dst = out_ptr + (offs_n * C + offs_c) * OH * OW + offs_o * OW + offs_w
    tl.store(dst, -val, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        sf_i = int(round(sf))
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        if self.mode in ("nearest", "nearest-exact") and sf_i == sf:
            BLOCK_W = max(16, triton.next_power_of_2(W))
            _upsample_neg_nearest[(N * C * OH,)](
                x, out, N, C, H, W, OH, OW, sf_i, BLOCK_W=BLOCK_W)
            return out

        if self.mode == "bilinear" and sf_i == sf:
            BLOCK_W = max(16, triton.next_power_of_2(OW))
            _upsample_neg_bilinear[(N * C * OH,)](
                x, out, N, C, H, W, OH, OW, sf, BLOCK_W=BLOCK_W)
            return out

        # bicubic / area / non-integer scale: faithful torch reference negation
        out = F.interpolate(x, scale_factor=sf, mode=self.mode)
        return torch.neg(out)
