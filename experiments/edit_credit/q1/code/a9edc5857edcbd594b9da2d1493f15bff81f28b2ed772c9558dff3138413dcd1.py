import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_upsample_kernel(X, Out, C, H, W, scale, BLOCK_C: tl.constexpr):
    # X: [N, C, H, W]; Out: [N, C, H*scale, W*scale]
    # Single fused kernel: log-softmax over channel dim (dim=1) then bilinear upsample.
    # Each program handles one output pixel (n, oh, ow) across all channels.
    pid = tl.program_id(0)
    out_w = W * scale
    out_h = H * scale
    n = pid // (out_h * out_w)
    rem = pid % (out_h * out_w)
    oh = rem // out_w
    ow = rem % out_w

    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C

    # --- log-softmax over channels for this (n, oh, ow) output pixel ---
    # input coords (bilinear, align_corners=False)
    in_h = (oh - 0.5) / scale + 0.5
    in_w = (ow - 0.5) / scale + 0.5
    h0 = tl.minimum(tl.floor(in_h).to(tl.int32), H - 1)
    w0 = tl.minimum(tl.floor(in_w).to(tl.int32), W - 1)
    h1 = tl.minimum(h0 + 1, H - 1)
    w1 = tl.minimum(w0 + 1, W - 1)
    fh = in_h - h0
    fw = in_w - w0

    base = n * C * H * W
    v00 = tl.load(X + base + (offs_c * H + h0) * W + w0, mask=mask_c, other=float('-inf'))
    v01 = tl.load(X + base + (offs_c * H + h0) * W + w1, mask=mask_c, other=float('-inf'))
    v10 = tl.load(X + base + (offs_c * H + h1) * W + w0, mask=mask_c, other=float('-inf'))
    v11 = tl.load(X + base + (offs_c * H + h1) * W + w1, mask=mask_c, other=float('-inf'))

    # gather the 4 bilinear neighbours per channel, then log-softmax over channels
    # top row (h0): interpolate w
    top = v00 * (1 - fw) + v01 * fw
    # bottom row (h1): interpolate w
    bot = v10 * (1 - fw) + v11 * fw

    # log-softmax must be applied to the *input* channel values, not the
    # interpolated ones. Reference does log_softmax first (over C), then upsample.
    # So compute log-softmax on each of the 4 corner channel-vectors, then bilinear.
    def _ls(v):
        m = tl.max(v, axis=0)
        e = tl.exp(v - m)
        s = tl.sum(e, axis=0)
        return tl.log(e) - tl.log(s)

    l00 = _ls(v00)
    l01 = _ls(v01)
    l10 = _ls(v10)
    l11 = _ls(v11)

    top_l = l00 * (1 - fw) + l01 * fw
    bot_l = l10 * (1 - fw) + l11 * fw
    out = top_l * (1 - fh) + bot_l * fh

    tl.store(Out + base + (offs_c * out_h + oh) * out_w + ow, out, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, in_channels, upscale_factor, mode):
        super().__init__()
        self.upscale_factor = upscale_factor
        self.mode = mode
        self.in_channels = in_channels

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = torch.as_tensor(x)
        N, C, H, W = x.shape
        scale = self.upscale_factor
        x = x.contiguous()
        out_h = H * scale
        out_w = W * scale
        up_out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        BLOCK_C = 32
        grid = (N * out_h * out_w,)
        _log_softmax_upsample_kernel[grid](
            x, up_out, C, H, W, scale,
            BLOCK_C=BLOCK_C,
        )
        return up_out
