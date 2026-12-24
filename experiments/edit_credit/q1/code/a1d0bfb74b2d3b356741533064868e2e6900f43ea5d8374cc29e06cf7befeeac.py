import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    x_ptr, w_ptr, out_ptr,
    B, C, H, W,          # input spatial dims
    H2, W2,              # output spatial dims (H + 2*pad_height, W + 2*pad_width)
    pad_h, pad_w,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H2 * W2
    mask = offs < total

    # decompose linear index over output (B, C, H2, W2)
    rem = offs
    w_idx = rem % W2
    rem = rem // W2
    h_idx = rem % H2
    rem = rem // H2
    c_idx = rem % C
    b_idx = rem // C

    # source coordinates in x
    sh = h_idx - pad_h
    sw = w_idx - pad_w
    inside = (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)

    x_lin = ((b_idx * C + c_idx) * H + sh) * W + sw
    x_safe = tl.where(inside, x_lin, 0)
    xv = tl.load(x_ptr + x_safe, mask=mask)
    xv = tl.where(inside, xv, value)

    w_lin = ((b_idx * C + c_idx) * H2 + h_idx) * W2 + w_idx
    wv = tl.load(w_ptr + w_lin, mask=mask)

    res = xv + wv * xv
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        pad_w = self.pad_width
        pad_h = self.pad_height
        H2 = H + 2 * pad_h
        W2 = W + 2 * pad_w
        out = torch.empty((B, C, H2, W2), dtype=x.dtype, device=x.device)

        total = B * C * H2 * W2
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            B, C, H, W, H2, W2,
            pad_h, pad_w,
            self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
