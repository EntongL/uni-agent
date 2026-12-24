import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sign_into_kernel(SRC, DST, W, W_out, H, BLOCK: tl.constexpr):
    # 2D elementwise sign of the interior region, written into the zero-padded
    # dst at the interior offset (base already advanced past top/left).
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :]
    m = (r < H) & (c < W)
    x = tl.load(SRC + r * W + c, mask=m)
    tl.store(DST + r * W_out + c, tl.sign(x), mask=m)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = tuple(int(v) for v in value)

    def forward(self, x):
        pad_top, pad_bottom, pad_left, pad_right = self.value
        N, C, H, W = x.shape
        H_out = H + pad_top + pad_bottom
        W_out = W + pad_left + pad_right
        x = x.contiguous()
        y = F.pad(x, self.value, mode='constant', value=0)
        blk = 16
        y2 = y[:, :, pad_top:pad_top + H, pad_left:pad_left + W]
        _sign_into_kernel[(triton.cdiv(H, blk), triton.cdiv(W, blk))](
            x, y2, W, W_out, H, BLOCK=blk)
        return y
