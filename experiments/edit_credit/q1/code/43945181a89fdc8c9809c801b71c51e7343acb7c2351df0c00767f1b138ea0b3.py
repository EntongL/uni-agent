import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X_ptr, O_ptr,
    R, Cn,
    BLOCK_C: tl.constexpr,
):
    # Softmax over rows (dim 0) for every column, then count_nonzero over
    # rows (dim 1) -> one scalar per column j, stored as a [1, C] block.
    offs_c = tl.arange(0, BLOCK_C)
    base = X_ptr + offs_c

    acc = tl.zeros([BLOCK_C], dtype=X_ptr.dtype.element_ty)
    for r in range(R):
        row = tl.load(base + r * Cn)
        m_row = tl.max(row, axis=0)
        e = tl.exp(row - m_row)
        s = tl.sum(e, axis=0)
        p = e / s
        acc += (p != 0.0).to(X_ptr.dtype.element_ty)

    out = tl.reshape(acc.to(tl.int32), (1, BLOCK_C))
    tl.store(O_ptr + tl.arange(0, 1)[:, None] * Cn + offs_c[None, :], out)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, Cn = x.shape
        tmp = torch.empty((1, Cn), device=x.device, dtype=torch.int32)
        BLOCK_C = triton.next_power_of_2(Cn)
        _softmax_count_nonzero_kernel[(1,)](x, tmp, R, Cn, BLOCK_C=BLOCK_C)
        percol = tmp.view(Cn)                       # per-column count (C,)
        return torch.count_nonzero(percol, dim=1)   # exact count_nonzero(x, dim=1)
