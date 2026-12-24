import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, Y,
                        min_val, max_val,
                        pad_left, pad_top,
                        H, W,  # input height, width
                        TILE_W: tl.constexpr, TILE_H: tl.constexpr):
    pid_bc = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    out_h = H + pad_top * 2
    out_w = W + pad_left * 2

    h_idx = pid_h * TILE_H + tl.arange(0, TILE_H)
    w_idx = pid_w * TILE_W + tl.arange(0, TILE_W)

    # source coordinates (can be negative -> padding region)
    sh = h_idx - pad_top
    sw = w_idx - pad_left

    valid_h = (sh >= 0) & (sh < H)
    valid_w = (sw >= 0) & (sw < W)
    valid = valid_h[:, None] & valid_w[None, :]

    in_base = X + pid_bc * H * W
    raw = tl.load(in_base + sh[:, None] * W + sw[None, :],
                  mask=valid, other=0.0)
    # clamp the (possibly placeholder) value first, then replace padded cells
    val = tl.minimum(tl.maximum(raw, min_val), max_val)
    val = tl.where(valid, val, 0.0)

    out_base = Y + pid_bc * out_h * out_w
    dst = out_base + h_idx[:, None] * out_w + w_idx[None, :]
    tl.store(dst, val, mask=(h_idx[:, None] < out_h) & (w_idx[None, :] < out_w))


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        # torch ConstantPad2d pad_size = (pad_left, pad_right, pad_top, pad_bottom)
        self.pad_left = int(pad_size[0])
        self.pad_right = int(pad_size[1])
        self.pad_top = int(pad_size[2])
        self.pad_bottom = int(pad_size[3])
        self.padding_value = float(padding_value)

    def forward(self, x):
        B, C, H, W = x.shape
        out_h = H + self.pad_top + self.pad_bottom
        out_w = W + self.pad_left + self.pad_right
        y = torch.empty((B, C, out_h, out_w), dtype=x.dtype, device=x.device)

        TILE_W = 32
        TILE_H = 4

        grid = (B * C,
                triton.cdiv(out_h, TILE_H),
                triton.cdiv(out_w, TILE_W))
        _clamp_pad2d_kernel[grid](
            x, y,
            self.min_val, self.max_val,
            self.pad_left, self.pad_top,
            H, W,
            TILE_W=TILE_W, TILE_H=TILE_H,
        )
        return y
