import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, S, stride_row,
                        BLOCK_SIZE: tl.constexpr, CHUNK: tl.constexpr):
    # One program per row. Row-major: row index r -> element base r * stride_row.
    # Softmax over the last (inner) axis of length S, then elementwise cos.
    row = tl.program_id(0)
    base = x_ptr + row * stride_row
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S
    x = tl.load(base + offs, mask=mask, other=float("-inf"))

    # Global max over the row (online reduction, chunked) for numerical stability.
    m = tl.full((), float("-inf"), tl.float32)
    for c in tl.range(0, BLOCK_SIZE, CHUNK):
        lo = c + tl.arange(0, CHUNK)
        cmask = lo < S
        cx = tl.load(base + lo, mask=cmask, other=float("-inf"))
        m = tl.maximum(m, tl.max(cx, axis=0))

    # Online (running) softmax with Kahan compensation to reduce summation drift.
    s = tl.zeros((BLOCK_SIZE,), tl.float32)
    e = tl.zeros((BLOCK_SIZE,), tl.float32)
    comp = tl.zeros((BLOCK_SIZE,), tl.float32)
    for c in tl.range(0, BLOCK_SIZE, CHUNK):
        lo = c + tl.arange(0, CHUNK)
        cmask = lo < S
        cx = tl.load(base + lo, mask=cmask, other=float("-inf"))
        ex = tl.exp(cx - m)
        # Kahan-compensated accumulation of the denominator.
        y = ex - comp
        t = s + y
        comp = (t - s) - y
        s = t
        e = tl.where(cmask, ex, e)

    denom = tl.sum(s, axis=0)
    y = e / denom
    y = tl.math.cos(y)

    out_base = out_ptr + row * stride_row
    tl.store(out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        S = shape[self.dim]
        outer = 1
        for i in range(self.dim):
            outer *= shape[i]
        inner = 1
        for i in range(self.dim + 1, len(shape)):
            inner *= shape[i]
        out = torch.empty_like(x)
        row = outer * inner
        stride_row = inner
        BLOCK_SIZE = triton.next_power_of_2(S)
        CHUNK = 32
        _softmax_cos_kernel[(row,)](x, out, S, stride_row,
                                    BLOCK_SIZE=BLOCK_SIZE, CHUNK=CHUNK)
        return out
