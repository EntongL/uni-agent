import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_deg2rad_kernel(X, Y,
                        N, C, H, W,
                        out_H, out_W,
                        pad_w1, pad_w2, pad_h1, pad_h2,
                        radian_scaling,
                        DEGREES_PER_RAD: tl.constexpr,
                        BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    # row encodes (n, c, oh)
    oh = row % out_H
    tmp = row // out_H
    c = tmp % C
    n = tmp // C

    offs = tl.arange(0, BLOCK_W)
    ow = offs

    sw = ow - pad_w1
    sh = oh - pad_h1
    valid = (sw >= 0) & (sw < W) & (sh >= 0) & (sh < H) & (ow < out_W)

    src = ((n * C + c) * H + sh) * W + sw
    val = tl.load(X + src, mask=valid, other=0.0)
    val = val * DEGREES_PER_RAD
    val = val * radian_scaling
    dst = (row * out_W) + ow
    tl.store(Y + dst, val, mask=(ow < out_W))


class ModelNew(nn.Module):
    def __init__(self, pad_width_1, pad_height_1, pad_width_2, pad_height_2, radian_scaling):
        super().__init__()
        self.pad_width_1 = pad_width_1
        self.pad_height_1 = pad_height_1
        self.pad_width_2 = pad_width_2
        self.pad_height_2 = pad_height_2
        self.radian_scaling = radian_scaling

    def forward(self, x):
        N, C, H, W = x.shape
        out_H = H + self.pad_height_1 + self.pad_height_2
        out_W = W + self.pad_width_1 + self.pad_width_2
        out = torch.empty((N, C, out_H, out_W), dtype=x.dtype, device=x.device)

        rows = N * C * out_H
        BLOCK_W = triton.next_power_of_2(out_W)
        grid = (rows,)
        _pad_deg2rad_kernel[grid](
            x, out,
            N, C, H, W,
            out_H, out_W,
            self.pad_width_1, self.pad_width_2, self.pad_height_1, self.pad_height_2,
            self.radian_scaling,
            DEGREES_PER_RAD=3.14159265358979323846 / 180.0,
            BLOCK_W=BLOCK_W,
        )
        return out
