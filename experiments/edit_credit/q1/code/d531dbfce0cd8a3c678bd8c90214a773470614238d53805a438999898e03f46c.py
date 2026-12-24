import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr, out_ptr,
    in_channels, height, width,
    kh, kw, dh, dw, ph, pw, sh, sw,
    h_out, w_out,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    row = tl.program_id(1)

    col_idx = tl.arange(0, BLOCK_W)
    col_mask = col_idx < w_out

    result = tl.full([BLOCK_W], float('inf'), dtype=tl.float32)

    for c in range(in_channels):
        for ki in range(kh):
            in_row = row * sh - ph + ki * dh
            for kj in range(kw):
                in_col = col_idx * sw - pw + kj * dw
                # bounds check for input
                valid = (in_row >= 0) & (in_row < height) & (in_col >= 0) & (in_col < width) & col_mask
                base = ((n * in_channels + c) * height + in_row) * width + in_col
                val = tl.load(x_ptr + base, mask=valid, other=float('inf'))
                result = tl.min(result, val)

    out_idx = row * w_out + col_idx
    tl.store(out_ptr + n * (h_out * w_out) + out_idx, result, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kh = kernel_size[0] if isinstance(kernel_size, tuple) else kernel_size
        self.kw = kernel_size[1] if isinstance(kernel_size, tuple) else kernel_size
        self.dh = dilation[0] if isinstance(dilation, tuple) else dilation
        self.dw = dilation[1] if isinstance(dilation, tuple) else dilation
        self.ph = padding[0] if isinstance(padding, tuple) else padding
        self.pw = padding[1] if isinstance(padding, tuple) else padding
        self.sh = stride[0] if isinstance(stride, tuple) else stride
        self.sw = stride[1] if isinstance(stride, tuple) else stride

    def forward(self, x):
        n, c, h, w = x.shape
        h_out = (h + 2 * self.ph - self.dh * (self.kh - 1) - 1) // self.sh + 1
        w_out = (w + 2 * self.pw - self.dw * (self.kw - 1) - 1) // self.sw + 1
        out = torch.empty((n, h_out * w_out), dtype=x.dtype, device=x.device)
        BLOCK_W = 128
        grid = (n, h_out)
        _unfold_min_kernel[grid](
            x, out,
            c, h, w,
            self.kh, self.kw, self.dh, self.dw, self.ph, self.pw, self.sh, self.sw,
            h_out, w_out,
            BLOCK_W=BLOCK_W,
        )
        return out
