import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X1, X2, OUT, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.full((), 1.0, dtype=X1.dtype.element_ty)
    # Naive sequential row-wise product over d = x1 - x2, in element order
    # (identical op order to torch.prod(dim=1)). Each element is folded in via
    # a one-hot scalar select + tl.sum, keeping acc a scalar (no type mix).
    for start in range(0, K, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < K
        a = tl.load(X1 + row * K + offs, mask=mask)
        b = tl.load(X2 + row * K + offs, mask=mask)
        d = a - b
        for i in tl.static_range(BLOCK_SIZE):
            sel = (offs == (start + i)) & mask
            acc = tl.sum(tl.where(sel, acc * d, 0.0), axis=0)
    tl.store(OUT + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        R, K = x1.shape
        out = torch.empty((R,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = min(64, triton.next_power_of_2(K))
        _prod_kernel[(R,)](x1, x2, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
