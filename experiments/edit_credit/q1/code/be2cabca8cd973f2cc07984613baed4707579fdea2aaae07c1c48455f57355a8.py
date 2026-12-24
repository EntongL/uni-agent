import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_dim1_kernel(X, OUT, total, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    base = X + row * total
    for start in range(0, total, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs)
        x = tl.where(x != x, 0.0, x)
        acc += x
    s = tl.sum(acc, 0)
    tl.store(OUT + row, s)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        if len(self.new_shape) != 2 or self.new_shape[0] is None or self.new_shape[1] is None:
            x = torch.reshape(x, self.new_shape)
            return torch.nansum(x, dim=1)
        B, F = self.new_shape
        x = x.contiguous()
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        total = x.numel()
        BLOCK_SIZE = 256
        _nansum_dim1_kernel[(B,)](x, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out
