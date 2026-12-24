import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_colsoftmax_kernel(X, OUT,
                            M, N,
                            BLOCK_M: tl.constexpr):
    # Compute out = softmax(tanh(x), dim=1) on an (M, N) input whose logical
    # rows are contiguous.  Each program handles one logical row (length M);
    # the row is gathered strided through the flat buffer.  The result is
    # written to the same flat location (row-major logical layout).
    row = tl.program_id(0)
    base = row * M

    offs = tl.arange(0, BLOCK_M)
    mask = offs < M

    # Load the logical row contiguously.
    x = tl.load(X + base + offs, mask=mask)

    # tanh elementwise.
    xt = tl.math.tanh(x)

    # Softmax over the row.
    m = tl.max(xt, axis=0)
    e = tl.exp(xt - m)
    s = tl.sum(e, axis=0)
    y = e / s

    # Write back to the same flat location.
    tl.store(OUT + base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        # Logical rows of length M are contiguous in the flat buffer; launch
        # one program per logical row.
        BLOCK_M = triton.next_power_of_2(M)
        _tanh_colsoftmax_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out
