import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, idx_ptr, out_ptr,
    N, C, H, W,
    KH, KW,
    DIL, PAD,
    C_out, L,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= N:
        return
    # gather index for this batch element (shape (C*KH*KW, 1))
    idx = tl.load(idx_ptr + pid * C_out)
    # idx = col in unfold: col = ((oh * W) + ow) * C + c
    col = idx
    c = col % C
    col_c = col // C
    oh = col_c // W
    ow = col_c % W
    # source pixel (single column, full C*KH*KW)
    src_h = oh * DIL + PAD
    src_w = ow * DIL + PAD
    base = ((pid * C + c) * H + src_h) * W + src_w
    for k in range(KH * KW):
        kh = k // KW
        kw = k % KW
        sh = src_h + kh * DIL
        sw = src_w + kw * DIL
        mask = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
        v = tl.load(x_ptr + base + kh * DIL * W + kw * DIL, mask=mask, other=0.0)
        # output channel layout: c*KH*KW + kh*KW + kw
        tl.store(out_ptr + pid * C_out + c * (KH * KW) + k, v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        N, C, H, W = x.shape
        k = self.kernel_size
        if isinstance(k, (tuple, list)):
            KH, KW = int(k[0]), int(k[1])
        else:
            KH = KW = int(k)
        d = self.dilation
        if isinstance(d, (tuple, list)):
            DILH, DILW = int(d[0]), int(d[1])
        else:
            DILH = DILW = int(d)
        p = self.padding
        if isinstance(p, (tuple, list)):
            if len(p) == 2:
                PADH, PADW = int(p[0]), int(p[1])
            else:
                PADW, PADH = int(p[0]), int(p[1])
        else:
            PADH = PADW = int(p)

        Lh = H + 2 * PADH - DILH * (KH - 1)
        Lw = W + 2 * PADW - DILW * (KW - 1)
        L = Lh * Lw
        C_out = C * KH * KW

        out = torch.empty((N, C_out, 1), device=x.device, dtype=x.dtype)
        # one program per batch element
        grid = (N,)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W, KH, KW,
            DILH, PADH,
            C_out, L,
            BLOCK=1,
        )
        return out
