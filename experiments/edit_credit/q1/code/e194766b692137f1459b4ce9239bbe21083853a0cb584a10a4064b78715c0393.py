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
# Layout: one program per output element.  pid = tl.program_id(0) indexes the
# flattened tensor; each program loads a single scalar element, compares it to
# -inf, and stores the boolean.  grid = numel (no min() wrap, no host loop).
# ---------------------------------------------------------------------------


@triton.jit
def _isneginf_kernel(X, OUT):
    pid = tl.program_id(0)
    x = tl.load(X + pid)
    is_neginf = (x == float("-inf"))
    tl.store(OUT + pid, is_neginf)


def _isneginf_triton(x):
    x = x.contiguous()
    n = x.numel()
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    _isneginf_kernel[(n,)](x, out)
    return out


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        for param in self.params:
            x = _isneginf_triton(x)
        return x
