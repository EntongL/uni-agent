import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full((), 1.0, dtype=X1.dtype.element_ty)
    for start in range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        a = tl.load(X1 + row * K + offs, mask=mask)
        b = tl.load(X2 + row * K + offs, mask=mask)
        d = a - b
        acc = acc * tl.where(mask, d, 1.0)
    tl.store(OUT + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = min(256, triton.next_power_of_2(K))
        _prod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
