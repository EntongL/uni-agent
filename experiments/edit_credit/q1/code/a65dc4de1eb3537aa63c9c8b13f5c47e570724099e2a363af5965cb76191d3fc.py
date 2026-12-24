import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        H, W,
                        C, ks_h, ks_w,
                        shift,
                        N_out,
                        BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    pid = tl.program_id(1)

    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < N_out

    h = offs // W
    w = offs % W

    # gather base coords in rolled image (circular shift by -shift)
    base_h = (h - shift) % H
    base_w = (w - shift) % W

    b_stride = C * H * W

    for ci in tl.static_range(C):
        for kh in tl.static_range(ks_h):
            for kw in tl.static_range(ks_w):
                src_h = (base_h + kh) % H
                src_w = (base_w + kw) % W
                src_idx = b * b_stride + ci * H * W + src_h * W + src_w
                val = tl.load(X + src_idx, mask=mask, other=0.0)
                out_idx = b * (C * ks_h * ks_w * N_out) + ((ci * ks_h + kh) * ks_w + kw) * N_out + offs
                tl.store(Out + out_idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.ks_h = kernel_size[0]
        self.ks_w = kernel_size[1]
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        shift = self.shift_amount
        ks_h = self.ks_h
        ks_w = self.ks_w
        N_out = H * W

        out = torch.empty((B, C * ks_h * ks_w, N_out), device=x.device, dtype=x.dtype)

        BLOCK_N = 128
        n_blocks = triton.cdiv(N_out, BLOCK_N)
        grid = (B, n_blocks)
        _roll_unfold_kernel[grid](
            x, out,
            H, W,
            C, ks_h, ks_w,
            shift,
            N_out,
            BLOCK_N=BLOCK_N,
        )
        return out
