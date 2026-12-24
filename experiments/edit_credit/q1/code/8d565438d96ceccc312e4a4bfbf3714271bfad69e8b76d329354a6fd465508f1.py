import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Y,
                     C,
                     SCALE,
                     ADD,
                     BLOCK_C: tl.constexpr):
    # One program per contiguous 128-element block (dim-3 channel block).
    # Reads X[p*C : p*C+C] (C==BLOCK_C contiguous floats), computes a block
    # statistic and stores one scalar into Y[p].
    # y = log2(stat) * SCALE + ADD.
    p = tl.program_id(0)
    off_c = tl.arange(0, BLOCK_C)
    val = tl.load(X + p * C + off_c)
    s = tl.sum(val)
    stat = s / BLOCK_C
    y = tl.log2(stat) * SCALE + ADD
    tl.store(Y + p, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        C = x.shape[-1]
        NT = x.numel() // C
        out = torch.empty(NT, device=x.device, dtype=x.dtype)
        BLOCK_C = 128
        _max_log2_kernel[(NT,)](x, out, C, 1.0, 0.0, BLOCK_C=BLOCK_C)
        return out
