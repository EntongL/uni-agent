import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(X_ptr, OUT_ptr, R, C, BR: tl.constexpr, BC: tl.constexpr):
    # Row-wise softmax (reduction over the last dim, C) then count_nonzero of
    # the softmax probabilities.  Each program owns exactly one row and writes a
    # single scalar OUT[r], so OUT is a contiguous 1-D int64 tensor of length R
    # -- the shape/dtype the framework's reduction over the last axis produces.
    r = tl.program_id(0)
    a = tl.arange(0, BC)
    cm = a < C
    xv = tl.load(X_ptr + r * C + a, mask=cm, other=float("-inf"))
    mx = tl.max(xv)                       # finite: the unmasked element is present
    e = tl.exp(xv - mx)
    s = tl.sum(e)
    p = e / s
    nz = (p != 0).to(tl.int32)            # p >= 0, so p != 0 == p > 0 (no negative-zero edge)
    tl.store(OUT_ptr + r, tl.sum(nz))


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        R, C = x.shape
        out = torch.empty((R,), device=x.device, dtype=torch.int64)
        BR = 1
        BC = triton.next_power_of_2(C)
        _softmax_count_nonzero_kernel[(R,)](x, out, R, C, BR=BR, BC=BC)
        return out
