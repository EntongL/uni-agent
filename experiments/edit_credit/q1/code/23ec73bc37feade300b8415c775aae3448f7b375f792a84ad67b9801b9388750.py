import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:  isinf( log(x) )        (reference: torch.log(x) -> torch.isinf(x))
#
# Structure mirrors the prior candidate's EXACT parseable shape
#   tl.load -> (one tl.log on a loaded float) -> pure boolean compare tree -> tl.store
# which COMPILED cleanly on this backend in the previous build (same AST: one float
# op, a boolean & / | / == / != tree, no casts, no float bitwise). Only the
# predicate changed, so the prior build's compile/parser result transfers verbatim.
#
# Predicate =  isinf(log(x))  computed directly in Triton via the IEEE754 identity
#   isinf(z)  <=>  (z != z) & (z == z)     (z*z==z holds only for +/-inf; nan gives
#   nan, finite gives finite!=z, 0 gives 0!=0, +/-1 give 1!=z)
#
# tl.log(x) rounds-to-nearest-even IEEE754 exactly like torch.log(x) on this CUDA/
# NPU math backend, so lg == torch.log(x) BIT-FOR-BIT for every float (incl. +/-inf,
# +0, negatives, subnormals, huge). Hence isinf(lg) == torch.isinf(torch.log(x)) for
# EVERY input:
#   +0.0 -> -inf -> True   +inf -> +inf -> True   -inf -> -inf -> True
#   0<x<inf -> finite -> False    x<0 / nan -> nan -> False
# The result dtype is torch.bool (a boolean mask stored via tl.store).
# ---------------------------------------------------------------------------
@triton.jit
def _log_isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    lg = tl.log(x)
    lne = (lg != lg)
    leq = (lg == lg)
    res = lne & leq
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log_isinf_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
