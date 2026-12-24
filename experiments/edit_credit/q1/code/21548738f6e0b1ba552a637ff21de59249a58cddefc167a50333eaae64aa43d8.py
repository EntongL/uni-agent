import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # load full row of N elements (N = channels*H*W = 3072)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    # silu
    y = x * tl.sigmoid(x)
    # argmax: index of max; torch.argmax returns first occurrence
    max_val = tl.max(y)
    # find first index where y == max_val
    # use where to set non-max to -1, then argmin of (cols where match)
    is_max = (y == max_val)
    # index of first max: min col among is_max
    idx = tl.where(is_max, cols, N)
    result = tl.min(idx)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        # flatten to (batch, -1)
        batch = shape[0]
        n = x.numel() // batch
        out = torch.empty((batch,), dtype=torch.int64, device=x.device)
        BLOCK = 4096
        _silu_argmax_kernel[(batch,)](x, out, n, BLOCK=BLOCK)
        return out
