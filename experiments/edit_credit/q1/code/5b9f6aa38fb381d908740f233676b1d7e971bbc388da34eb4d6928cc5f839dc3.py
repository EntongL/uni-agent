import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, Y,
                        min_val, max_val,
                        pad_w, pad_h,
                        H, W,  # input height, width
                        TILE_W: tl.constexpr, TILE_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    out_h = H + pad_h * 2
    out_w = W + pad_w * 2

    h_idx = pid_h * TILE_H + tl.arange(0, TILE_H)
    w_idx = pid_w * TILE_W + tl.arange(0, TILE_W)

    # source coordinates (can be negative -> padding region)
    sh = h_idx - pad_h
    sw = w_idx - pad_w

    valid_h = (sh >= 0) & (sh < H)
    valid_w = (sw >= 0) & (sw < W)
    valid = valid_h[:, None] & valid_w[None, :]

    in_base = X + pid_b * H * W + pid_c * H * W
    val = tl.load(in_base + sh[:, None] * W + sw[None, :],
                  mask=valid, other=0.0)
    val = tl.minimum(tl.maximum(val, min_val), max_val)

    out_base = Y + pid_b * out_h * out_w + pid_c * out_h * out_w
    dst = out_base + h_idx[:, None] * out_w + w_idx[None, :]
    tl.store(dst, val, mask=(h_idx[:, None] < out_h) & (w_idx[None, :] < out_w))


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        # pad_size = (pad_left, pad_right, pad_top, pad_bottom)
        self.pad_left = int(pad_size[0])
        self.pad_right = int(pad_size[1])
        self.pad_top = int(pad_size[2])
        self.pad_bottom = int(pad_size[3])
        self.pad_w = self.pad_left + self.pad_right
        self.pad_h = self.pad_top + self.pad_bottom
        self.padding_value = float(padding_value)

    def forward(self, x):
        B, C, H, W = x.shape
        out_h = H + self.pad_h
        out_w = W + self.pad_w
        y = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)

        TILE_W = 32
        TILE_H = 4

        grid = (B, C,
                triton.cdiv(out_h, TILE_H),
                triton.cdiv(out_w, TILE_W))
        _clamp_pad2d_kernel[grid](
            x, y,
            self.min_val, self.max_val,
            self.pad_w, self.pad_h,
            H, W,
            TILE_W=TILE_W, TILE_H=TILE_H,
        )
        return y
