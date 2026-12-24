import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    # Exact row-wise product via sign * exp(sum(log|d|)), d = x1 - x2.
    # logabs and sgn are scalar loop-carried accumulators (no type mix).
    logabs = tl.full((), 0.0, dtype=X1.dtype.element_ty)
    sgn = tl.full((), 1.0, dtype=X1.dtype.element_ty)
    for start in range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        a = tl.load(X1 + row * K + offs, mask=mask)
        b = tl.load(X2 + row * K + offs, mask=mask)
        d = a - b
        logabs = logabs + tl.sum(tl.math.log(tl.math.abs(d)), axis=0)
        for i in tl.static_range(BLOCK_SIZE):
            sel = (offs == (start + i)) & mask
            sgn = sgn * tl.sum(tl.where(sel, tl.math.sign(d), 0.0), axis=0)
    val = sgn * tl.math.exp(logabs)
    tl.store(OUT + row, val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = min(32, triton.next_power_of_2(K))
        _prod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
