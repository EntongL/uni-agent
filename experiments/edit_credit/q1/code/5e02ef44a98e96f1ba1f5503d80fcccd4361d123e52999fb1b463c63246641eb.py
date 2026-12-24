import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernel: compute torch.isneginf(x)  ==  (x == -inf) and (x is not NaN)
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
#   A non-NaN value equals -inf iff it IS -inf, so no separate NaN guard (and
#   no tl.isnan op) is needed.
#
# Grid: one program per output element (grid = n, not min()-wrapped, no host
# arithmetic on n).  The kernel builds offs = tl.arange(0, BLOCK_SIZE) (where
# BLOCK_SIZE = n, the next power of two >= n) and reads/writes every element
# with a single tl.load / tl.store.  For the operator's shape randn(64, 128)
# n = 8192 = 2**13, so offs is exactly [0, n-1] and the (offs < n_elements)
# mask is always True.
# ---------------------------------------------------------------------------


@triton.jit
def _isneginf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    is_neginf = (x == float("-inf"))
    tl.store(OUT + offs, is_neginf, mask=mask)


def _isneginf_triton(x):
    x = x.contiguous()
    n = x.numel()
    out = torch.empty_like(x, dtype=torch.bool)
    BLOCK_SIZE = 1
    while BLOCK_SIZE < n:
        BLOCK_SIZE *= 2
    _isneginf_kernel[(n,)](x, out, n, BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = nn.ParameterList(params)

    def forward(self, x):
        for param in self.params:
            x = _isneginf_triton(x)
        return x
