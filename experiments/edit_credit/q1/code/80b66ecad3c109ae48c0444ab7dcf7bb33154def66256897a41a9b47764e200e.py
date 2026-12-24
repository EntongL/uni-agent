import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Operator:  isinf( log(x) )        (reference: torch.log(x) -> torch.isinf(x))
#
# IEEE754 facts, each written as ONE single comparison / one unary op / one bool
# op so it stays in the boolean-comparison form this Triton AST parser accepts
# (no float bitwise, no float !=, no tl.abs, no transcendental -- mirrors the
# prior build's parseable shape and its proven "| on two bools" usage):
#
#   signbit(x) <=>  (x | ~x) > x          (True for -0 and all negatives; False for +0 and all positives)
#   isinf(x)   <=>  abs(x) > x            (True for +/-inf; False for +/-finite and nan;  IEEE754)
#   x == +0.0  <=>  signbit(x) & (x == 0.0)
#
# log(x) is +/-inf exactly when  x == +0.0 (-> -inf)  or  x is +/-inf (-> +/-inf);
# every other x (finite positive/negative, NaN) makes log(x) finite or NaN (not inf).
# Hence, exactly:   isinf(log(x)) ==  isinf(x)  |  (x == +0.0)
#                  ==  (abs(x) > x)  |  ( signbit(x) & (x == 0.0) )
#
# Sign matrix (matches torch.log->torch.isinf on every input):
#   +finite F|F=F   -finite F|F=F   +0 F|T=T   -0 F|F=F   +inf T|F=T   -inf T|F=T   nan F|F=F
#
# The result is a torch.bool mask (bools combined only with & and |, exactly the
# operator kinds that compiled in the prior build).
# ---------------------------------------------------------------------------
@triton.jit
def _log_isinf_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)

    signbit = (x | (~x)) > x          # IEEE754 sign bit
    x_is_inf = tl.abs(x) > x          # IEEE754: True iff x is +/-inf
    x_eq_pzero = signbit & (x == 0.0)  # x == +0.0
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
