import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d(X, Y, C, W, P, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    outw = W + 2 * P
    x_base = X + (b * C + c) * W
    y_base = Y + (b * C + c) * outw

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < outw
    src = offs - P
    src = tl.where(src < 0, 0, src)
    src = tl.where(src >= W, W - 1, src)
    val = tl.load(x_base + src, mask=mask, other=0.0)
    tl.store(y_base + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        B, C, W = x.shape
        P = self.padding_size
        outw = W + 2 * P
        y = torch.empty((B, C, outw), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(outw)
        _replication_pad1d[(B * C,)](x, y, C, W, P, BLOCK_SIZE=BLOCK_SIZE)
        return y
