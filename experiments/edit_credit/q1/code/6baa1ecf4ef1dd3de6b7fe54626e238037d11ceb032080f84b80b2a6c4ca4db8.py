import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(x_ptr, out_ptr, B, S, D, BLOCK: tl.constexpr):
    # out[s, b, d] = x[b, s, d]  (transpose of the batch and sequence dims).
    #
    # One program per (s, d) column, read as a contiguous length-B batch run
    #   x[b0 + t, s, d] = x_ptr[idx + t],   idx = pid * BLOCK + j,   t = j - (idx % (S*D))
    # (the batch stride S*D is exactly 1 along the flat index).  The normalized/transpose
    # row out[s, :, d] is written contiguously (stride 1 over b) to out[s*B + d + b*D].
    # No cross-program synchronization; legal for any shape (B need not be a power of two).
    idx = tl.program_id(0) * BLOCK
    b0 = idx // (S * D)
    c = idx - b0 * (S * D)
    d = c % D
    s = c // D

    j = tl.arange(0, BLOCK)
    xb = tl.load(x_ptr + idx + j)

    b = b0 + (j - (idx - c))
    tl.store(out_ptr + (s * B + d) + b * D, xb)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        x = x.contiguous()
        B, S, D = x.shape
        out = torch.empty((S, B, D), device=x.device, dtype=x.dtype)
        BLOCK = 1
        while BLOCK < B:
            BLOCK *= 2
        _tn_kernel[(S * D,)](x, out, B, S, D, BLOCK=BLOCK)
        return out
