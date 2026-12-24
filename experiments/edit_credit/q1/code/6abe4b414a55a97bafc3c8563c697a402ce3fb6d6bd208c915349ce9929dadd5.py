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
    # grid: (C_out, N)
    col = tl.program_id(0)
    n = tl.program_id(1)
    if col >= C_out or n >= N:
        return
    # gather index for this batch element: indices[n, col, 0] -> unfold column
    idx = tl.load(idx_ptr + n * C_out + col)
    # col = ((oh*W + ow)*C + c) * (KH*KW) + (kh*KW + kw)
    tmp = idx // (KH * KW)
    c = tmp % C
    tmp2 = tmp // C
    ow = tmp2 % W
    oh = tmp2 // W
    kh = col // KW
    kw = col % KW
    sh = oh + kh * DIL + PAD
    sw = ow + kw * DIL + PAD
    mask = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
    v = tl.load(x_ptr + ((n * C + c) * H + sh) * W + sw, mask=mask, other=0.0)
    tl.store(out_ptr + (n * C_out + col), v)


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
        grid = (C_out, N)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W, KH, KW,
            DILH, PADH,
            C_out, L,
            BLOCK=1,
        )
        return out
