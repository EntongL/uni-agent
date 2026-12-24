import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_max_kernel(X, W, OUT,
                      C, HW,
                      max_value,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    c = offs // HW
    x = tl.load(X + offs, mask=mask)
    w = tl.load(W + c, mask=mask)
    x = tl.maximum(x, max_value)
    # NPU PReLU keeps the per-channel weight in bf16; replicate that rounding.
    w_bf = w.to(tl.bfloat16)
    neg = (w_bf * x).to(tl.float32)
    y = tl.where(x > 0, x, neg)
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channel_num, negative_slope, max_value):
        super(ModelNew, self).__init__()
        self.prelu = nn.PReLU(channel_num, init=negative_slope)
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        w = self.prelu.weight
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(HW, BLOCK_SIZE),)
        _prelu_max_kernel[grid](x, w, out, C, HW, self.max_value,
                                BLOCK_SIZE=BLOCK_SIZE)
        return out
