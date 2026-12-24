import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_softmax_kernel(X, OUT, R, C, BLOCK_C: tl.constexpr):
    # Softmax over the last (contiguous) axis of a row-major 2D tensor.
    # The reference first does torch.clone(x) (a pure copy whose values equal
    # x) and then torch.softmax(x, dim=-1); the clone is value-preserving so it
    # is folded away and we read directly from X, computing softmax in fp32.
    row = tl.program_id(0)
    base = X + row * C
    out_base = OUT + row * C

    # Pass 1: numerically stable max over the row.
    m = tl.full((), float("-inf"), tl.float32)
    for start in range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        v = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(v))

    # Pass 2: sum of exp(x - m) over the row.
    s = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for start in range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        v = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        e = tl.where(mask, tl.exp(v - m), 0.0)
        s += e
    denom = tl.sum(s)

    # Pass 3: write exp(x - m) / sum.
    for start in range(0, C, BLOCK_C):
        offs = start + tl.arange(0, BLOCK_C)
        mask = offs < C
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.exp(v - m) / denom
        tl.store(out_base + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super(ModelNew, self).__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        dim = self.input_shape
        out = torch.empty_like(x)
        if x.dim() == 2:
            R, C = x.shape
        elif x.dim() == 1:
            R, C = 1, x.shape[0]
        else:
            R, C = x.shape[0], x.numel() // x.shape[0]
        BLOCK_C = 1024
        _row_softmax_kernel[(R,)](x, out, R, C, BLOCK_C=BLOCK_C)
        return out
