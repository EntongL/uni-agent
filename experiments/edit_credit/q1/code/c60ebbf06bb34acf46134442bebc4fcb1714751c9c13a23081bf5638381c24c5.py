import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _replication_pad1d_kernel(X, Y, N, C, W, P, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = row // C
    c = row % C

    x_base = X + row * W
    y_base = Y + row * (W + 2 * P)

    for off in tl.range(0, W + 2 * P, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        src = tl.minimum(tl.maximum(idx - P, 0), W - 1)
        mask = idx < (W + 2 * P)
        val = tl.load(x_base + src, mask=mask)
        tl.store(y_base + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_channels, output_channels, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        N, C, W = x.shape
        P = self.padding_size
        y = torch.empty((N, C, W + 2 * P), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (N * C,)
        _replication_pad1d_kernel[grid](x, y, N, C, W, P, BLOCK=BLOCK)
        return y
