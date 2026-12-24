import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernel: compute torch.isneginf(x)  ==  (x == -inf)
#
# Reference semantics (verified on torch):
#   isneginf(0)=False  isneginf(1)=False  isneginf(-inf)=True
#   isneginf(+inf)=False  isneginf(NaN)=False  isneginf(-1)=False
#
# Value logic:  out = (x == float("-inf"))
#   * -inf : bit-equal to -inf -> True
#   * +inf : distinct bit pattern from -inf -> False
#   * NaN  : NaN compares unequal to everything -> False
#   * finite: -> False
#   A non-NaN value equals -inf iff it IS -inf, so no separate NaN guard is
#   needed.
#
# The reference body re-applies torch.isneginf(x) once per param, but the
# params are unused scalars and isneginf(x) is idempotent, so every pass yields
# the identical tensor.  A single pass is therefore bit-exact equivalent to the
# reference; the redundant per-param repetition is collapsed into one kernel
# launch (no Python loop).
#
# Layout: standard contiguous elementwise mapping over the 2D tensor.  Each
# program owns one (row, col) element; contiguous offset pid_m*N + pid_n.  No
# reshape, no while-loop, no vectorized tl.arange, no min()-wrapped grid.
# ---------------------------------------------------------------------------


@triton.jit
def _isneginf_kernel(X, OUT, N):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    off = pid_m * N + pid_n
    x = tl.load(X + off)
    tl.store(OUT + off, x == float("-inf"))


def _isneginf_triton(x):
    x = x.contiguous()
    M = x.shape[0]
    N = x.shape[1]
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    grid = (M, N)
    _isneginf_kernel[grid](x, out, N)
    return out


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        return _isneginf_triton(x)
