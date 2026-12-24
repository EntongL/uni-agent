import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(base + offs, mask=mask)
    x = tl.where(x == x, x, 0.0)
    tl.store(out_ptr + row, tl.sum(x, axis=0))


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        # Reshape x to self.new_shape (B, -1); contiguous, so row length is the
        # total size divided by the leading dim. The Triton kernel does the
        # per-row NaN-sum (NaN treated as 0) over the flat data.
        if isinstance(self.new_shape, (tuple, list)):
            B = self.new_shape[0]
        else:
            B = self.new_shape
        K = x.numel() // B
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _nansum_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
