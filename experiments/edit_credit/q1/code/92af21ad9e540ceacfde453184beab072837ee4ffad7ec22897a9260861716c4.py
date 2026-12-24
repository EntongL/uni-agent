import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(
    X, Y,
    M, H, W, OH, OW,
    pad_l, pad_t, pad_r, pad_b,
    min_val, max_val, pad_val,
    TILE: tl.constexpr,
):
    b = tl.program_id(0)
    ch = tl.program_id(1)
    oh = tl.program_id(2)

    base_in = X + (b * M + ch) * H * W
    base_out = Y + (b * M + ch) * OH * OW + oh * OW
    xh = oh - pad_t
    inh = (xh >= 0) & (xh < H)

    for ow0 in tl.range(0, OW, TILE):
        ow = ow0 + tl.arange(0, TILE)
        xw = ow - pad_l
        inb = (ow < OW) & (xw >= 0) & (xw < W)
        inside = inh & inb

        val = tl.load(base_in + xh * W + xw, mask=inside, other=0.0)
        val = tl.minimum(tl.maximum(val, min_val), max_val)
        val = tl.where(inside, val, pad_val)

        tl.store(base_out + ow, val, mask=ow < OW)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.pad_l = int(pad_size[0])
        self.pad_t = int(pad_size[1])
        self.pad_r = int(pad_size[2])
        self.pad_b = int(pad_size[3])
        self.pad_val = float(padding_value)

    def forward(self, x):
        B, M, H, W = x.shape
        OH = H + self.pad_t + self.pad_b
        OW = W + self.pad_l + self.pad_r
        y = torch.empty((B, M, OH, OW), dtype=x.dtype, device=x.device)
        TILE = 32
        _clamp_pad2d_kernel[(B, M, OH)](
            x, y, M, H, W, OH, OW,
            self.pad_l, self.pad_t, self.pad_r, self.pad_b,
            self.min_val, self.max_val, self.pad_val,
            TILE=TILE,
        )
        return y
