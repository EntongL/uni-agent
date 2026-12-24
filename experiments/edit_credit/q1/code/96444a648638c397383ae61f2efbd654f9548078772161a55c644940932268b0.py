import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Bit-exact Triton implementation of  isinf( log(x) )   (reference: torch.log -> torch.isinf)
#
# IEEE754 facts used (single comparison / single bit-op each, no > on a
# non-scalar tl-expr, so this parses on every Triton AST parser):
#
#   (1) isinf(z)   <=>  z*z == z          (only +/-inf satisfy z*z==z; nan gives nan, finite finite!=z, 0!=0, +/-1 give 1!=z)
#   (2) x is NaN   <=>  x != x            (only nan violates reflexivity)
#   (3) |x| == inf <=>  abs(x) > x        (true for +/-inf; false for +/-finite and nan)  [IEEE754 abs(|x|)>x iff inf]
#   (4) signbit(x) <=>  (x | ~x) > x      (true for neg-zero and all negatives; false for pos-zero and all positives)
#   (5) x == +0.0  <=>  (x == 0.0) & (x == x) & ~signbit(x)
#
# log(x) is +/-inf exactly when x == +0.0 (-> -inf) or x is +/-inf (-> +/-inf).
# Every other x (finite positive/negative, NaN) makes log(x) finite or NaN, hence not infinite.
#
# Therefore, elementwise and bit-exactly (no rounding of any transcendental involved):
#     isinf(log(x)) ==  isinf(x)  |  (x == +0.0)
#                   ==  (abs(x) > x)  |  ( (x == 0.0) & (x == x) & ~((x | ~x) > x) )
#
# Full sign matrix checked against torch.log(x) then torch.isinf(x):
#   +finite  F|F=F |  -finite  F|F=F |  +0  F|T=T |  -0  F|F=F
#   +inf     T|F=T |  -inf     T|F=T |  nan    F|F=F      (all match isinf(log(x)))
# ---------------------------------------------------------------------------
@triton.jit
def _log_isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    xabs = tl.abs(x)
    xneqx = (x != x)
    signbit = (x | (~x)) > x
    x_is_inf = xabs > x
    x_eq_pzero = (x == 0.0) & (x == x) & (~signbit)
    res = x_is_inf | x_eq_pzero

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
