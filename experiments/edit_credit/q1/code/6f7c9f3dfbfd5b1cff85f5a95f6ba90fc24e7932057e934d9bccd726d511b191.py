import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_unfold_kernel(
    X, Y,
    H, W,
    K_h, K_w,
    d_h, d_w,
    p_h, p_w,
    s_h, s_w,
    out_h, out_w,
    C: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    mask = pos < out_h * out_w

    oh = pos // out_w
    ow = pos % out_w
    # input top-left of the (dilated) receptive field
    base_h = oh * s_h - p_h
    base_w = ow * s_w - p_w

    c = tl.arange(0, C)
    i = tl.arange(0, K_h)
    j = tl.arange(0, K_w)

    # per-channel window: [BLOCK_OUT, C, K_h, K_w]
    h_in = base_h[:, None, None, None] + i[None, None, :, None] * d_h
    w_in = base_w[:, None, None, None] + j[None, None, None, :] * d_w
    in_bounds = (h_in >= 0) & (h_in < H) & (w_in >= 0) & (w_in < W)

    ptrs = X + c[None, :, None, None] * (H * W) \
        + h_in * W + w_in
    xw = tl.load(ptrs, mask=in_bounds, other=float("inf"))
    m = tl.min(xw, axis=(2, 3))          # [BLOCK_OUT, C]
    res = tl.min(m, axis=1)              # [BLOCK_OUT]
    res = tl.where(mask, res, 0.0)
    tl.store(Y + pos * C + c, res[:, None])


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

        y = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        n_out = out_h * out_w
        BLOCK_OUT = 32
        grid = (triton.cdiv(n_out, BLOCK_OUT),)

        for b in range(N):
            xb = x[b].contiguous()
            _min_unfold_kernel[grid](
                xb, y[b], H, W,
                self.k_h, self.k_w,
                self.d_h, self.d_w,
                self.p_h, self.p_w,
                self.s_h, self.s_w,
                out_h, out_w,
                C=C, BLOCK_OUT=BLOCK_OUT,
            )

        return y
