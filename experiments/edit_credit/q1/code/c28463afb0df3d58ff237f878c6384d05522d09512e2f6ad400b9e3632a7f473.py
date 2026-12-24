import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_pad2d_kernel(X, Y,
                        N, C, H, W, OH, OW,
                        L, T, R, B,
                        min_val, max_val, pad_val,
                        OUT_PER_NC, TOTAL,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    for start in range(base, TOTAL, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < TOTAL
        # decompose flat output index into (n, c, oh, ow)
        ow = offs % OW
        tmp = offs // OW
        oh = tmp % OH
        nc = tmp // OH
        c = nc % C
        n = nc // C
        src_h = oh - T
        src_w = ow - L
        in_h = (src_h >= 0) & (src_h < H)
        in_w = (src_w >= 0) & (src_w < W)
        inside = in_h & in_w & m
        src_off = ((n * C + c) * H + src_h) * W + src_w
        src_val = tl.load(X + src_off, mask=inside, other=0.0)
        clamped = tl.minimum(tl.maximum(src_val, min_val), max_val)
        val = tl.where(inside, clamped, pad_val)
        tl.store(Y + offs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, min_val, max_val, pad_size, padding_value):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val
        self.pad_size = tuple(pad_size)
        self.padding_value = padding_value

    def forward(self, x):
        N, C, H, W = x.shape
        L, T, R, B = self.pad_size
        OH = H + T + B
        OW = W + L + R
        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
        OUT_PER_NC = OH * OW
        TOTAL = N * C * OUT_PER_NC
        BLOCK_SIZE = 256
        grid = (256,)
        _clamp_pad2d_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            L, T, R, B,
            float(self.min_val), float(self.max_val), float(self.padding_value),
            OUT_PER_NC, TOTAL,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
