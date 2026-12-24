import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(X, Out, C, H, W, BLOCK_C: tl.constexpr):
    # X: [C, H, W] for one batch element; log-softmax over channel dim (dim=1 of [N,C,H,W])
    # Each program handles one (h, w) pixel across all channels.
    h = tl.program_id(0)
    w = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    ptr = X + (offs_c * H + h) * W + w
    x = tl.load(ptr, mask=mask_c, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp) - tl.log(sum_exp)
    tl.store(Out + (offs_c * H + h) * W + w, log_softmax, mask=mask_c)


@triton.jit
def _bilinear_upsample_kernel(In, Out, C, H, W, scale, BLOCK_C: tl.constexpr):
    # In: [C, H, W]; Out: [C, H*scale, W*scale]
    # Each program handles one output pixel (oh, ow) across all channels.
    oh = tl.program_id(0)
    ow = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    # input coords
    in_h = (oh - 0.5) / scale + 0.5
    in_w = (ow - 0.5) / scale + 0.5
    h0 = tl.minimum(tl.floor(in_h).to(tl.int32), H - 1)
    w0 = tl.minimum(tl.floor(in_w).to(tl.int32), W - 1)
    h1 = tl.minimum(h0 + 1, H - 1)
    w1 = tl.minimum(w0 + 1, W - 1)
    fh = in_h - h0
    fw = in_w - w0
    base = offs_c * H * W
    v00 = tl.load(In + base + h0 * W + w0, mask=mask_c, other=0.0)
    v01 = tl.load(In + base + h0 * W + w1, mask=mask_c, other=0.0)
    v10 = tl.load(In + base + h1 * W + w0, mask=mask_c, other=0.0)
    v11 = tl.load(In + base + h1 * W + w1, mask=mask_c, other=0.0)
    top = v00 * (1 - fw) + v01 * fw
    bot = v10 * (1 - fw) + v11 * fw
    out = top * (1 - fh) + bot * fh
    tl.store(Out + base + oh * (W * scale) + ow, out, mask=mask_c)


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
        log_softmax_out = torch.empty_like(x)
        BLOCK_C = 32
        grid_ls = (H, W)
        for n in range(N):
            _log_softmax_kernel[grid_ls](
                x[n], log_softmax_out[n], C, H, W,
                BLOCK_C=BLOCK_C,
            )
        out_h = H * scale
        out_w = W * scale
        up_out = torch.empty((N, C, out_h, out_w), dtype=x.dtype, device=x.device)
        grid_up = (out_h, out_w)
        for n in range(N):
            _bilinear_upsample_kernel[grid_up](
                log_softmax_out[n], up_out[n], C, H, W, scale,
                BLOCK_C=BLOCK_C,
            )
        return up_out
