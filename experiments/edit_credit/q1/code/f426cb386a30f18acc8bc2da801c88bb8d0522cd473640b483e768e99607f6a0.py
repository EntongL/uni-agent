import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.deg2rad multiplies by pi/180; this constant is distinct from the
# radian_scaling argument passed in by the reference operator.
DEG2RAD_CONST = 0.017453292519943295769236907684889


@triton.jit
def _pad_deg2rad_kernel(x_ptr, y_ptr,
                        B, C, H, W,
                        H_in, W_in,
                        ph1, pw1,
                        scale,
                        deg2rad_const,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H * W
    mask = offs < total

    # decompose flat output index into (b, c, h, w)
    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    b = tmp // C

    h_in = h - ph1
    w_in = w - pw1

    in_bounds = (h_in >= 0) & (h_in < H_in) & (w_in >= 0) & (w_in < W_in)

    # input flat index (b, c, H_in, W_in)
    in_flat = ((b * C + c) * H_in + h_in) * W_in + w_in
    in_flat_safe = tl.where(in_bounds & mask, in_flat, 0)

    val = tl.load(x_ptr + in_flat_safe, mask=in_bounds & mask, other=0.0)
    val = val * deg2rad_const
    val = val * scale
    tl.store(y_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        ph1, pw1 = self.pad_height_1, self.pad_width_1
        ph2, pw2 = self.pad_height_2, self.pad_width_2
        H = H_in + ph1 + ph2
        W = W_in + pw1 + pw2

        x = x.contiguous()
        y = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)

        total = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _pad_deg2rad_kernel[grid](
            x, y,
            B, C, H, W,
            H_in, W_in,
            ph1, pw1,
            self.radian_scaling,
            DEG2RAD_CONST,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
