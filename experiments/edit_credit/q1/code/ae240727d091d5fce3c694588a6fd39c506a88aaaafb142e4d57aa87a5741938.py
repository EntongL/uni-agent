import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(X, Out, C, H, W, total, BLOCK_C: tl.constexpr):
    # X: [N, C, H, W]; Out: [N, C, H, W]
    # log-softmax over channel dim (dim=1). Fixed grid of 65535 programs.
    pid = tl.program_id(0)
    for idx in range(pid, total, 65535):
        # idx indexes over N*H*W pixels; each pixel has C channels
        n = idx // (H * W)
        rem = idx % (H * W)
        h = rem // W
        w = rem % W
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        base = n * C * H * W
        ptr = base + (offs_c * H + h) * W + w
        x = tl.load(X + ptr, mask=mask_c, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        exp = tl.exp(x - x_max)
        sum_exp = tl.sum(exp, axis=0)
        log_softmax = tl.log(exp) - tl.log(sum_exp)
        tl.store(Out + ptr, log_softmax, mask=mask_c)


@triton.jit
def _bilinear_upsample_kernel(In, Out, C, H, W, scale, total, BLOCK_C: tl.constexpr):
    # In: [N, C, H, W]; Out: [N, C, H*scale, W*scale]
    # bilinear upsample. Fixed grid of 65535 programs.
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
        # PyTorch bilinear (align_corners=False): in = (out + 0.5) / scale - 0.5
        in_h = (oh + 0.5) / scale - 0.5
        in_w = (ow + 0.5) / scale - 0.5
        h0 = tl.minimum(tl.floor(in_h).to(tl.int32), H - 1)
        w0 = tl.minimum(tl.floor(in_w).to(tl.int32), W - 1)
        h1 = tl.minimum(h0 + 1, H - 1)
        w1 = tl.minimum(w0 + 1, W - 1)
        fh = in_h - h0
        fw = in_w - w0
        base = n * C * H * W
        v00 = tl.load(In + base + (offs_c * H + h0) * W + w0, mask=mask_c, other=0.0)
        v01 = tl.load(In + base + (offs_c * H + h0) * W + w1, mask=mask_c, other=0.0)
        v10 = tl.load(In + base + (offs_c * H + h1) * W + w0, mask=mask_c, other=0.0)
        v11 = tl.load(In + base + (offs_c * H + h1) * W + w1, mask=mask_c, other=0.0)
        top = v00 * (1 - fw) + v01 * fw
        bot = v10 * (1 - fw) + v11 * fw
        out = top * (1 - fh) + bot * fh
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
        BLOCK_C = 32
        # Step 1: log-softmax over channels
        log_softmax_out = torch.empty_like(x)
        total_ls = N * H * W
        _log_softmax_kernel[(65535,)](
            x, log_softmax_out, C, H, W, total_ls,
            BLOCK_C=BLOCK_C,
        )
        # Step 2: bilinear upsample
        out_h = H * scale
        out_w = W * scale
        up_out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        total_up = N * out_h * out_w
        _bilinear_upsample_kernel[(65535,)](
            log_softmax_out, up_out, C, H, W, scale, total_up,
            BLOCK_C=BLOCK_C,
        )
        return up_out
