import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Y, radian_scaling,
                        B, C, H, W,
                        H_pad, W_pad,
                        pad_height_1, pad_width_1,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H_pad * W_pad
    mask = offs < total

    w_idx = offs % W_pad
    h_idx = (offs // W_pad) % H_pad
    c_idx = (offs // (W_pad * H_pad)) % C
    b_idx = (offs // (W_pad * H_pad * C)) % B

    # reverse the pad to map to input coords
    iw = w_idx - pad_width_1
    ih = h_idx - pad_height_1
    in_mask = mask & (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)

    in_offs = ((b_idx * C + c_idx) * H + ih) * W + iw
    x_val = tl.load(X + in_offs, mask=in_mask, other=0.0)

    rad = x_val * 0.017453292519943295
    y_val = rad * radian_scaling
    tl.store(Y + offs, y_val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H, W = x.shape
        H_pad = H + self.pad_height_1 + self.pad_height_2
        W_pad = W + self.pad_width_1 + self.pad_width_2
        y = torch.empty((B, C, H_pad, W_pad), device=x.device, dtype=x.dtype)

        total = B * C * H_pad * W_pad
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_deg2rad_kernel[grid](
            x, y, self.radian_scaling,
            B, C, H, W, H_pad, W_pad,
            self.pad_height_1, self.pad_width_1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y


def get_inputs():
    batch_size = 64
    height = 128
    width = 256
    return [torch.randn(batch_size, 1, height, width)]


def get_init_inputs():
    return [1, 1, 2, 2, 0.0174532925]
