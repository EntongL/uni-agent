import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _masked_fill_kernel(X, Out, N, split_size, fill_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // N
    col = pid % N
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=0.0)
    result = tl.where(x == 0, tl.full([BLOCK], fill_value, dtype=x.dtype), x)
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, split_size, fill_value):
        super().__init__()
        self.split_size = split_size
        self.fill_value = fill_value

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        rows = x.shape[0]
        for c in range(2, 13):
            BLOCK = 2 ** c
            if BLOCK >= N:
                break
        grid = (rows * (N // BLOCK),)
        _masked_fill_kernel[grid](x, out, N, self.split_size, self.fill_value, BLOCK=BLOCK)
        return out
