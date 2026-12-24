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
    C9,
    KH, KW,
    TILE_P: tl.constexpr,
):
    # grid: (B, C9) -> 32 * 144 = 4608 programs
    # Each program loops over L * P output positions
    pid_b = tl.program_id(0)
    pid_c9 = tl.program_id(1)

    c = pid_c9 // (KH * KW)
    ij = pid_c9 % (KH * KW)
    i = ij // KW
    j = ij % KW

    # For each (l, p): src_h = l*stride_h + i*dil - pad, src_w = p*stride_w + j*dil - pad
    # Loop over l, and within each l, loop over p in tiles
    for l in range(0, L):
        src_h = l * stride_h + i * dilation - padding
        sh_valid = (src_h >= 0) & (src_h < H)

        for p0 in range(0, P, TILE_P):
            p_offsets = p0 + tl.arange(0, TILE_P)
            p_mask = p_offsets < P

            src_w = p_offsets * stride_w + j * dilation - padding
            valid = sh_valid & (src_w >= 0) & (src_w < W) & p_mask

            x_val = tl.load(
                x_ptr + pid_b * (C * H * W) + c * (H * W) + src_h * W + src_w,
                mask=valid, other=0.0,
            )
            x_val = tl.maximum(x_val, 0.0)

            out_idx = ((pid_b * C9 + pid_c9) * L + l) * P + p_offsets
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

        C9 = C * KH * KW
        out = torch.empty((B, C9, L, P), dtype=x.dtype, device=x.device)

        TILE_P = 32
        grid = (B, C9)

        _relu_unfold_kernel[grid](
            x, out,
            B, C, H, W,
            L, P,
            st, st,
            pad, dil,
            C9, KH, KW,
            TILE_P=TILE_P,
        )

        return out
