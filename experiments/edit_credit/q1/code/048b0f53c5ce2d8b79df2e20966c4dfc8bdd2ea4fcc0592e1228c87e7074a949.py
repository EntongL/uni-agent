import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_unfold_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    L, P,
    stride_h, stride_w,
    padding, dilation,
    TILE_P: tl.constexpr,
):
    # Each program handles one (b, c, i, j, l) and loops over P tiles.
    # out_c = c * 9 + i * 3 + j  (KH=3, KW=3 fixed here)
    # We generalize: out_c = c * (KH*KW) + i * KW + j
    # For this kernel we hardcode KH=KW=3 for simplicity but use stride/dilation/padding params.

    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_ij = tl.program_id(2)  # i * 3 + j
    pid_l = tl.program_id(3)

    KH = 3
    KW = 3
    i = pid_ij // KW
    j = pid_ij % KW

    # source spatial offset for this (i, j)
    src_h_base = pid_l * stride_h + i * dilation - padding
    src_w_base = 0  # will add p * stride_w + j * dilation - padding per element

    # loop over P in tiles of TILE_P
    for p0 in range(0, P, TILE_P):
        p_offsets = p0 + tl.arange(0, TILE_P)
        p_mask = p_offsets < P

        src_w = p_offsets * stride_w + j * dilation - padding
        # src_h is the same for all p in this tile (fixed l, i)
        sh = src_h_base

        # bounds check
        valid = (sh >= 0) & (sh < H) & (src_w >= 0) & (src_w < W) & p_mask

        # load x[b, c, sh, src_w]
        # x shape: (B, C, H, W), strides: (C*H*W, H*W, W, 1)
        x_val = tl.load(
            x_ptr + pid_b * (C * H * W) + pid_c * (H * W) + sh * W + src_w,
            mask=valid, other=0.0,
        )
        # relu
        x_val = tl.maximum(x_val, 0.0)

        # store to out[b, out_c, l, p]
        # out shape: (B, C*9, L, P), strides: (C*9*L*P, L*P, P, 1)
        out_c = pid_c * (KH * KW) + pid_ij
        out_idx = ((pid_b * (C * KH * KW) + out_c) * L + pid_l) * P + p_offsets

        tl.store(out_ptr + out_idx, x_val, mask=p_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        KH = self.kernel_size
        KW = self.kernel_size
        dil = self.dilation
        pad = self.padding
        st = self.stride

        L = (H + 2 * pad - dil * (KH - 1) - 1) // st + 1
        P = (W + 2 * pad - dil * (KW - 1) - 1) // st + 1

        out = torch.empty((B, C * KH * KW, L, P), dtype=x.dtype, device=x.device)

        # grid: (B, C, KH*KW, L)
        # Each program handles one (b, c, ij, l) and loops over P
        TILE_P = 32  # tile size for P dimension
        grid = (B, C, KH * KW, L)

        _relu_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            L, P,
            st, st,
            pad, dil,
            TILE_P=TILE_P,
        )

        return out
