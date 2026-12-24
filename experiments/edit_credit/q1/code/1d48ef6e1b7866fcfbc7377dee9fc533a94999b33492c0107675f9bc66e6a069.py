import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Y, HALF, NROWS, BLOCK: tl.constexpr):
    # Each program handles one output row of length HALF.
    row = tl.program_id(0)
    base = row.to(tl.int64) * HALF
    offs = tl.arange(0, BLOCK)
    mask = offs < HALF

    a = tl.load(X + base + offs, mask=mask)
    b = tl.load(X + base + HALF + offs, mask=mask)

    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)

    sig = tl.sigmoid(b)
    out = a * sig
    tl.store(Y + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        last = shape[-1]
        half = last // 2
        out_shape = list(shape[:-1]) + [half]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        nrows = 1
        for d in shape[:-1]:
            nrows *= d
        if nrows == 0:
            return out
        BLOCK = triton.next_power_of_2(half)
        _relu6_glu_kernel[(nrows,)](x, out, half, nrows, BLOCK=BLOCK)
        return out
