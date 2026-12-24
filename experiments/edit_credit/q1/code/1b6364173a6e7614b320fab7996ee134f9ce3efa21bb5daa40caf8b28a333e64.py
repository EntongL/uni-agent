import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_rows_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    vals = tl.load(base + offs, mask=mask, other=0.0)
    vals = tl.where(tl.isfinite(vals), vals, 0.0)
    acc = tl.sum(vals, axis=0)
    tl.store(Out + row, acc)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(int(s) for s in new_shape)

    def forward(self, x):
        x = torch.reshape(x, self.new_shape)
        out_shape = list(x.shape)
        out_shape.pop(1)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        K = x.shape[1]
        x = x.contiguous()
        total = x.numel() // K
        BLOCK_SIZE = triton.next_power_of_2(K)
        _nansum_rows_kernel[(total,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
