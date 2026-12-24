import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference (cudallm level2): nn.Unfold then torch.min(dim=1).
# Unfold emits shape (N, C*K_h*K_w, out_h*out_w); min over dim=1 collapses the
# C*K_h*K_w window-tap axis, giving output (N, out_h*out_w) with
#   y[b, oh, ow] = min over (c, kh, kw) of the dilation-padded sliding window
#     in_h = oh*s_h - p_h + kh*d_h
#     in_w = ow*s_w - p_w + kw*d_w
#   (zero-padded / treated as +inf where out of the [0,H)x[0,W) domain).
#
# The whole N x (out_h*out_w) output is flattened into a single 1-D grid so the
# kernel is launched exactly once (no host-side Python loop over the batch).
# pid -> (b = pid // n_out, pos = pid % n_out) -> oh = pos // out_w, ow = pos % out_w.
# X is a contiguous (N,C,H,W) tensor, so the batch pointer is x + b*C*H*W and
# channels stride by H*W; no per-batch copy is made.
# The window/channel shape is constant per episode, so every tl.arange uses a
# literal bound and those dims are passed as tl.constexpr.
# This Ascend Triton reduce wrapper rejects a tuple axis, so the window axes
# are reduced with sequential single-axis tl.min calls (C, then K_h, then K_w).
# A wide BLOCK_OUT (256) gives each CTA more work and better memory reuse than
# the reference's tiny per-output block.


@triton.jit
def _min_unfold_kernel(X, Y,
                       H, W, out_h, out_w, n_out,
                       C: tl.constexpr,
                       K_h: tl.constexpr, K_w: tl.constexpr,
                       d_h: tl.constexpr, d_w: tl.constexpr,
                       p_h: tl.constexpr, p_w: tl.constexpr,
                       s_h: tl.constexpr, s_w: tl.constexpr,
                       BLOCK_OUT: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)   # [0, N*out_h*out_w)
    b = pos // n_out
    pos = pos % n_out
    mask = pos < out_h * out_w

    oh = pos // out_w
    ow = pos % out_w
    base_h = oh * s_h - p_h
    base_w = ow * s_w - p_w

    c = tl.arange(0, C)
    kh = tl.arange(0, K_h)
    kw = tl.arange(0, K_w)

    # window [BLOCK_OUT, C, K_h, K_w]
    h_in = base_h[:, None, None, None] + kh[None, None, :, None] * d_h
    w_in = base_w[:, None, None, None] + kw[None, None, None, :] * d_w
    in_bounds = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)

    ptrs = X + b[:, None, None, None] * (C * H * W) \
        + c[None, :, None, None] * (H * W) + h_in * W + w_in
    xw = tl.load(ptrs, mask=in_bounds, other=float("inf"))
    m = tl.min(xw, axis=3)        # [BLOCK_OUT, C, K_h]
    m = tl.min(m, axis=2)         # [BLOCK_OUT, C]
    m = tl.min(m, axis=1)         # [BLOCK_OUT]  (min over C)
    m = tl.where(mask, m, 0.0)
    tl.store(Y + pos, m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.k_h, self.k_w = int(kernel_size[0]), int(kernel_size[1])
        else:
            self.k_h = self.k_w = int(kernel_size)
        if isinstance(dilation, (tuple, list)):
            self.d_h, self.d_w = int(dilation[0]), int(dilation[1])
        else:
            self.d_h = self.d_w = int(dilation)
        if isinstance(padding, (tuple, list)):
            self.p_h, self.p_w = int(padding[0]), int(padding[1])
        else:
            self.p_h = self.p_w = int(padding)
        if isinstance(stride, (tuple, list)):
            self.s_h, self.s_w = int(stride[0]), int(stride[1])
        else:
            self.s_h = self.s_w = int(stride)

    def forward(self, x):
        N, C, H, W = x.shape
        out_h = (H + 2 * self.p_h - self.d_h * (self.k_h - 1) - 1) // self.s_h + 1
        out_w = (W + 2 * self.p_w - self.d_w * (self.k_w - 1) - 1) // self.s_w + 1
        n_out = out_h * out_w

        y = torch.empty((N, out_h, out_w), device=x.device, dtype=x.dtype)
        xc = x.contiguous()
        yc = y.view(N * n_out)
        BLOCK_OUT = 256
        grid = (triton.cdiv(N * n_out, BLOCK_OUT),)

        _min_unfold_kernel[grid](
            xc, yc, H, W, out_h, out_w, n_out,
            C=C,
            K_h=self.k_h, K_w=self.k_w,
            d_h=self.d_h, d_w=self.d_w,
            p_h=self.p_h, p_w=self.p_w,
            s_h=self.s_h, s_w=self.s_w,
            BLOCK_OUT=BLOCK_OUT,
        )

        return y
