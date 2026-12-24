import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_rows_kernel(X, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs, mask=mask, other=0.0)
    isnan = tl.isnan(x)
    vals = tl.where(isnan, 0.0, x)
    tl.store(OUT + row, tl.sum(vals, axis=0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        B, K = x.shape[0], x.shape[1]
        out = torch.empty(B, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(triton.next_power_of_2(K), 1)
        _nansum_rows_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
