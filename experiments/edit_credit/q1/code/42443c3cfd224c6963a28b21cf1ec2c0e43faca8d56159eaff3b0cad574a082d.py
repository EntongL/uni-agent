import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Out, Batch, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    w = pid % W
    b = pid // W
    h = tl.arange(0, BLOCK_H)
    hm = h < H
    x = tl.load(X + ((b * H + h) * W + w), mask=hm, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    s = e / tl.sum(e, axis=0)
    out = tl.exp(s)
    tl.store(Out + ((b * H + h) * W + w), out, mask=hm)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        grid = (batch * width,)
        _softmax_exp_kernel[grid](x, out, batch, height, width,
                                  BLOCK_H=triton.next_power_of_2(height),
                                  BLOCK_W=triton.next_power_of_2(width))
        return out
