import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X_ptr, OUT_ptr, R, C, BR: tl.constexpr):
    # One program per output column c (pid == c).
    # Reference semantics: softmax over dim 0 (R axis) for each column, then
    # count_nonzero over dim 0 -> OUT[c] = number of nonzero softmax values.
    c = tl.program_id(0)
    ar = tl.arange(0, BR)
    rm = ar < R
    xv = tl.load(X_ptr + ar * C + c, mask=rm, other=float("-inf"))
    mx = tl.max(xv)
    e = tl.exp(xv - mx)
    s = tl.sum(e)
    p = e / s
    # Masked lanes hold -inf -> exp(-inf) == 0 -> counted as zero, exactly as
    # a padded row would be. p is never negative, so p != 0 is the true test.
    nz = (p != 0).to(tl.int32)
    tl.store(OUT_ptr + c, tl.sum(nz))


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, C = x.shape
        out = torch.empty((C,), device=x.device, dtype=torch.int32)
        BR = triton.next_power_of_2(R)
        _softmax_count_nonzero_kernel[(C,)](x, out, R, C, BR=BR)
        return out
