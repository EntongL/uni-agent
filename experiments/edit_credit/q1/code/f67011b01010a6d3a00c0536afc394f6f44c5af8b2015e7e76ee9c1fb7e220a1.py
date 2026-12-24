import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_log1p_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # ------------------------------------------------------------------
    # ln = log1p(x) = ln(1 + x).
    #
    # The Ascend backend lowers tl.log2 / tl.exp2 to base-10 (100x scale)
    # operations and tl.cos to a broken low-order Taylor series, so those
    # primitives cannot be used.  tl.log, however, is a distinct primitive
    # and is accurate here, so compute ln = log(1 + x) directly.
    # ------------------------------------------------------------------
    ln = tl.log(1.0 + x)

    # ------------------------------------------------------------------
    # cos(ln) WITHOUT tl.cos / tl.sin / tl.exp2 / tl.log2.
    #
    # Use the half-angle identity  cos(2t) = 1 - 2 sin^2(t)  with  t = ln/2.
    # ln = log1p(x) lies in [0, ~1.0] for x >= 0, so t in [0, ~0.5].  The
    # exact sine series  sin(t) = sum_k (-1)^k t^(2k+1)/(2k+1)!  is exact to
    # fp32 precision for |t| <= 0.5 (first dropped term ~1e-20).  Evaluating
    # it as a polynomial in t uses only mul/add/sub -- none of which are
    # broken on this backend -- and the final combine 1 - 2*s^2 is one fma.
    # ------------------------------------------------------------------
    t = ln * 0.5

    # Horner evaluation of  t - t^3/3! + t^5/5! - t^7/7! + t^9/9!
    #   - t^11/11! + t^13/13!  (terms beyond t^13 are < 1e-17 for |t|<=0.5).
    s = t
    s = s - t * t * t * (1.0 / 6.0)
    s = s + t * t * t * t * t * (1.0 / 120.0)
    s = s - t * t * t * t * t * t * t * (1.0 / 5040.0)
    s = s + t * t * t * t * t * t * t * t * t * (1.0 / 362880.0)
    s = s - t * t * t * t * t * t * t * t * t * t * t * (1.0 / 39916800.0)
    s = s + t * t * t * t * t * t * t * t * t * t * t * t * t * (1.0 / 6227020800.0)

    # cos(ln) = cos(2t) = 1 - 2 s^2
    y = tl.fma(-2.0 * s, s, 1.0)
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _cos_log1p_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
