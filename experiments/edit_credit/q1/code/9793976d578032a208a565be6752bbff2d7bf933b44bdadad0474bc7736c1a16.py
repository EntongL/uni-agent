import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, idx_ptr, out_ptr,
    N, C, H, W,
    KH, KW,
    DILH, DILW,
    C_out,
):
    # grid: (N, C_out); program(0)=batch n, program(1)=output row (c*kh*kw+kh*KW+kw)
    n = tl.program_id(0)
    col = tl.program_id(1)
    # output row -> (c, kh, kw)
    tmp = col // (KH * KW)
    c = tmp // KW
    rem = tmp % KW
    kh = rem // KW
    kw = rem % KW
    # gather index for this batch/row: indices[n, col, 0] -> unfold column
    idx = tl.load(idx_ptr + (n * C_out + col))
    # unfold column layout: col = (oh*W + ow)*C + c ; c = idx % C
    tmp2 = idx // C
    ow = tmp2 % W
    oh = tmp2 // W
    sh = oh * DILH + kh * DILH
    sw = ow * DILW + kw * DILW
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
        grid = (N, C_out)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W, KH, KW,
            DILH, DILW,
            C_out,
        )
        return out
