import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, idx_ptr, out_ptr,
    N, C, H, W,
    KH, KW,
    DIL,
    C_out,
    BLOCK: tl.constexpr,
):
    # grid: (C_out, N); program(0)=output col, program(1)=batch n
    col = tl.program_id(0)
    n = tl.program_id(1)
    if col >= C_out or n >= N:
        return
    # gather index for this batch element: indices[n, col, 0] -> unfold column
    idx = tl.load(idx_ptr + (n * C_out + col))
    # unfold column layout: col = ((oh*W + ow)*C + c) * (KH*KW) + (kh*KW + kw)
    tmp = idx // (KH * KW)
    c = tmp % C
    tmp2 = tmp // C
    ow = tmp2 % W
    oh = tmp2 // W
    kh = col // KW
    kw = col % KW
    # F.unfold pads the input; negative source coords read 0.
    sh = oh * DIL + kh * DIL
    sw = ow * DIL + kw * DIL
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

        C_out = C * KH * KW
        out = torch.empty((N, C_out, 1), device=x.device, dtype=x.dtype)
        grid = (C_out, N)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W, KH, KW,
            DILH,
            C_out,
            BLOCK=1,
        )
        return out
