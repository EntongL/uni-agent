import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + tl.arange(0, BLOCK_SIZE)
        m = idx < N
        vals = tl.load(base + idx, mask=m, other=0.0)
        vals = tl.where(tl.isnan(vals), 0.0, vals)
        acc += vals
    res = tl.sum(acc, 0)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(new_shape)

    def forward(self, x):
        x2 = torch.reshape(x, self.new_shape).contiguous().view(2)
        M, N = x2.shape
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = min(1024, triton.next_power_of_2(max(N, 1)))
        _nansum_kernel[(M,)](x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
