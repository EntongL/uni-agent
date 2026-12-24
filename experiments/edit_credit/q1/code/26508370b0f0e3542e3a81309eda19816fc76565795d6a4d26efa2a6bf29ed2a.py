import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_upsample_kernel(X, Out, C, H, W, scale, total, BLOCK_C: tl.constexpr):
    # X: [N, C, H, W]; Out: [N, C, H*scale, W*scale]
    # Single fused kernel: log-softmax over channel dim (dim=1) then bilinear upsample.
    # Fixed grid of 65535 programs; each program strides over output pixels.
    pid = tl.program_id(0)
    out_w = W * scale
    out_h = H * scale
    for idx in range(pid, total, 65535):
        n = idx // (out_h * out_w)
        rem = idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w

        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        # PyTorch bilinear (align_corners=False) coordinate mapping:
        # in = (out + 0.5) * (in_size / out_size) - 0.5
        # For scale factor s: in_size/out_size = 1/s
        in_h = (oh + 0.5) / scale - 0.5
        in_w = (ow + 0.5) / scale - 0.5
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

        # log-softmax over channels for each of the 4 corner vectors
        m00 = tl.max(v00, axis=0)
        e00 = tl.exp(v00 - m00)
        s00 = tl.sum(e00, axis=0)
        l00 = tl.log(e00) - tl.log(s00)

        m01 = tl.max(v01, axis=0)
        e01 = tl.exp(v01 - m01)
        s01 = tl.sum(e01, axis=0)
        l01 = tl.log(e01) - tl.log(s01)

        m10 = tl.max(v10, axis=0)
        e10 = tl.exp(v10 - m10)
        s10 = tl.sum(e10, axis=0)
        l10 = tl.log(e10) - tl.log(s10)

        m11 = tl.max(v11, axis=0)
        e11 = tl.exp(v11 - m11)
        s11 = tl.sum(e11, axis=0)
        l11 = tl.log(e11) - tl.log(s11)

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
        N, C, H, W = x.shape
        scale = self.upscale_factor
        x = x.contiguous()
        out_h = H * scale
        out_w = W * scale
        up_out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        BLOCK_C = 32
        total = N * out_h * out_w
        grid = (65535,)
        _log_softmax_upsample_kernel[grid](
            x, up_out, C, H, W, scale, total,
            BLOCK_C=BLOCK_C,
        )
        return up_out
