import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowprod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * K
    offs = tl.arange(0, BLOCK_SIZE)
    acc = 1.0
    for s in tl.static_range(K // BLOCK_SIZE):
        m = offs + s * BLOCK_SIZE
        a = tl.load(X1 + base + m).to(tl.float32)
        b = tl.load(X2 + base + m).to(tl.float32)
        acc = acc * tl.sum(a - b, axis=0)
    tl.store(OUT + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _rowprod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
