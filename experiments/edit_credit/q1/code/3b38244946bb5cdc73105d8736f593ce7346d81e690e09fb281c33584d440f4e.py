import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, indices_ptr, out_ptr,
    B, C, H, W,
    KH, KW,
    dilation, padding,
    M, L,
    BLOCK: tl.constexpr,
):
    # grid: (B, C*KH*KW)
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    # indices has shape [B, C*KH*KW, 1]; the gathered unfold column
    idx = tl.load(indices_ptr + (pid_b * (C * KH * KW) + pid_c) * L)
    # unfold column -> output (row, col)
    out_r = idx // M
    out_c = idx % M
    # pid_c encodes (c, kh, kw) with c major
    c = pid_c // (KH * KW)
    kh = (pid_c % (KH * KW)) // KW
    kw = pid_c % KW
    # input spatial coordinate (zero-padded region)
    r_in = out_r * dilation + kh * dilation - padding
    c_in = out_c * dilation + kw * dilation - padding
    inb = (r_in >= 0) & (r_in < H) & (c_in >= 0) & (c_in < W)
    val = tl.load(x_ptr + ((pid_b * C + c) * H + r_in) * W + c_in,
                  mask=inb, other=0.0)
    tl.store(out_ptr + (pid_b * (C * KH * KW) + pid_c) * L, val)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        B, C, H, W = x.shape
        K = self.kernel_size
        D = self.dilation
        P = self.padding
        M = (H + 2 * P - D * (K - 1)) * (W + 2 * P - D * (K - 1))
        L = indices.shape[2]
        out = torch.empty((B, C * K * K, L), device=x.device, dtype=x.dtype)
        grid = (B, C * K * K)
        _unfold_gather_kernel[grid](
            x, indices, out,
            B, C, H, W, K, K, D, P, M, L,
            BLOCK=1,
        )
        return out
