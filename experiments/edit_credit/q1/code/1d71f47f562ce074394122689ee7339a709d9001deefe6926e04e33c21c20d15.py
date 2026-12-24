import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Out, C, W, P, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    row = tl.program_id(1)
    out_w = W + 2 * P
    offs = tl.arange(0, BLOCK)
    mask = offs < out_w
    src = tl.minimum(tl.maximum(offs - P, 0), W - 1)
    vals = tl.load(X + row * W + src, mask=mask, other=0.0)
    tl.store(Out + row * out_w + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        C = x.shape[1]
        W = x.shape[2]
        P = self.padding_size
        out_w = W + 2 * P
        out = torch.empty((x.shape[0], C, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 512
        grid = (x.shape[0], C)
        _replication_pad1d_kernel[grid](x, out, C, W, P, BLOCK=BLOCK)
        return out
