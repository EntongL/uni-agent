import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    X, W, OUT,
    n_rows, n_cols,
    in_channels,
    in_height, in_width,
    pad_height, pad_width,
    value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_rows

    r = offs // n_cols
    c = offs % n_cols

    # padded tensor layout: (batch, channels, H+2*ph, W+2*pw)
    out_h = in_height + 2 * pad_height
    out_w = in_width + 2 * pad_width

    b = r // (in_channels * out_h)
    rest = r % (in_channels * out_h)
    ch = rest // out_h
    ph_row = rest % out_h

    in_r = ph_row - pad_height
    in_c = c - pad_width

    inside = (in_r >= 0) & (in_r < in_height) & (in_c >= 0) & (in_c < in_width) & mask

    # x is contiguous (batch, channels, H, W)
    x_idx = ((b * in_channels + ch) * in_height + in_r) * in_width + in_c
    x_val = tl.load(X + x_idx, mask=inside, other=0.0)
    x_padded = tl.where(inside, x_val, value)

    w_idx = ((b * in_channels + ch) * out_h + ph_row) * out_w + c
    w_val = tl.load(W + w_idx, mask=mask, other=0.0)

    out = x_padded + w_val * x_padded
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self.batch_size = input_shape[0]
        self.in_channels = input_shape[1]
        self.height = input_shape[2]
        self.width = input_shape[3]
        self.out_height = input_shape[2] + 2 * pad_height
        self.out_width = input_shape[3] + 2 * pad_width

    def forward(self, x):
        batch = self.batch_size
        ch = self.in_channels
        H = self.height
        W = self.width
        ph = self.pad_height
        pw = self.pad_width
        OH = self.out_height
        OW = self.out_width

        out = torch.empty((batch, ch, OH, OW), device=x.device, dtype=x.dtype)
        n_rows = batch * ch * OH
        n_cols = OW
        total = n_rows * n_cols

        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            n_rows, n_cols,
            ch,
            H, W,
            ph, pw,
            self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
