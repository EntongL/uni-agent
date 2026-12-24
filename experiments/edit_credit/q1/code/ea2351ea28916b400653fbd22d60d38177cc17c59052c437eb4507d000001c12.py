import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(X, OUT, total, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    N = total // M
    base = X + row * N
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        m = idx < N
        vals = tl.load(base + idx, mask=m, other=0.0)
        notnan = vals == vals
        vals = tl.where(notnan, vals, 0.0)
        acc += vals
    res = tl.sum(acc, 0)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        M = self.new_shape[0]
        x2 = x.reshape(-1)
        total = x2.numel()
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        _nansum_kernel[(M,)](x2, out, total, M, BLOCK_SIZE=256)
        return out
