import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW, NS,
    KH: tl.constexpr, KW: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr,
):
    pid_n = tl.program_id(0)   # batch index
    pid_s = tl.program_id(1)   # spatial tile offset
    nprog = tl.num_programs(1)  # spatial programs per batch (== dim1)

    c = tl.arange(0, 32)
    hloc = tl.arange(0, KH)
    wloc = tl.arange(0, KW)

    # Input x layout: [B, C, H, W] contiguous. channel stride = H*W.
    xoff = pid_n * C * H * W + c[None, None, :] * H * W
    # Output layout: [B, C, OH, OW] contiguous. channel stride = OH*OW.
    ooff = pid_n * C * OH * OW + c * OH * OW

    # Each spatial program strides NS by nprog; covers all NS tiles.
    for idx in tl.range(pid_s, NS, nprog):
        pid_h = idx // OW
        pid_w = idx - pid_h * OW
        # Default MaxPool2d uses stride == kernel_size.
        hdim = (pid_h * SH + hloc[:, None, None]) * W
        wdim = (pid_w * SW + wloc[None, :, None])
        off = xoff + hdim + wdim
        vals = tl.load(x_ptr + off, mask=c[None, None, :] < C)
        mx = tl.max(vals, 0)
        mx = tl.max(mx, 0)
        # LeakyReLU default negative_slope=0.01
        l = tl.where(mx < 0, mx * 0.01, mx)
        # ELU default alpha=1.0
        e = tl.where(l < 0, tl.exp(l) - 1.0, l)
        tl.store(out_ptr + ooff + pid_h * OW + pid_w, e, mask=c < C)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        # Default MaxPool2d: stride == kernel_size, no padding.
        OH = (H - kh) // kh + 1
        OW = (W - kw) // kw + 1
        NS = OH * OW
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        # Fixed spatial grid of 256 programs looping NS via tl.num_programs(1);
        # grid = (B, 256) keeps the flat launch (<= 65535) under the coreDim
        # limit while every spatial program strides all NS output tiles.
        grid = (B, 256)
        _maxpool2d_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW, NS, kh, kw, kh, kw)
        return out
