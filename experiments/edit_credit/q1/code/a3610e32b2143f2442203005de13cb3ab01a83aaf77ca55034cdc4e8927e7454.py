import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(x, out, H, W):
    # each program handles one (batch, w) column: softmax over H then sigmoid
    w = tl.program_id(0)
    b = tl.program_id(1)
    base = b * H * W
    col = x[base + tl.arange(0, H) * W + w]
    cmax = tl.max(col)
    e = tl.exp(col - cmax)
    s = e / tl.sum(e)
    result = tl.sigmoid(s)
    out[base + tl.arange(0, H) * W + w] = result


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        B, H, W = shape[0], shape[1], shape[2]
        grid = (W, B)
        _softmax_sigmoid_kernel[grid](x, out, H, W)
        return out
