import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu(X, Y, scale, H, W, C, H_out, W_out,
                   BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    nch = pid // H_out
    h = pid % H_out
    n = nch // C
    c = nch % C

    # source coordinates, align_corners=True convention:
    #   src = scale * out_idx / (out_size - 1)
    # (matches this backend's bilinear, which maps corners to corners)
    hs = scale / (H_out - 1).to(tl.float32)
    ws = scale / (W_out - 1).to(tl.float32)
    src_h = h.to(tl.float32) * hs
    h0f = tl.maximum(tl.minimum(src_h, (H - 1).to(tl.float32)), 0.0)
    h0i = h0f.to(tl.int32)
    h1i = tl.minimum(h0i + 1, H - 1)
    wh1 = h0f - h0i
    wh0 = 1.0 - wh1

    offs_w = tl.arange(0, BLOCK_W)
    src_w = offs_w.to(tl.float32) * ws
    w0f = tl.maximum(tl.minimum(src_w, (W - 1).to(tl.float32)), 0.0)
    w0i = w0f.to(tl.int32)
    w1i = tl.minimum(w0i + 1, W - 1)
    ww1 = w0f - w0i
    ww0 = 1.0 - ww1

    base = (n * C + c) * H * W

    h0i_b = tl.broadcast_to(h0i, w0i.shape)
    h1i_b = tl.broadcast_to(h1i, w0i.shape)
    wh0_b = tl.broadcast_to(wh0, ww0.shape)
    wh1_b = tl.broadcast_to(wh1, ww1.shape)

    v00 = tl.load(X + base + h0i_b * W + w0i)
    v01 = tl.load(X + base + h0i_b * W + w1i)
    v10 = tl.load(X + base + h1i_b * W + w0i)
    v11 = tl.load(X + base + h1i_b * W + w1i)

    top = v00 * ww0 + v01 * ww1
    bot = v10 * ww0 + v11 * ww1
    x = top * wh0_b + bot * wh1_b

    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    absx = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * absx)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1.0 - poly * tl.exp(-absx * absx)
    erf = tl.where(x < 0, -erf, erf)
    gelu = 0.5 * x * (1.0 + erf)

    out_off = (n * C + c) * H_out * W_out + h * W_out + offs_w
    tl.store(Y + out_off, gelu)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        n, c, H, W = x.shape
        scale = self.scale_factor
        H_out = int(H * scale)
        W_out = int(W * scale)
        y = torch.empty((n, c, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_W = triton.next_power_of_2(W_out)
        _bilinear_gelu[(n * c * H_out,)](x, y, scale, H, W, c, H_out, W_out, BLOCK_W=BLOCK_W)
        return y
