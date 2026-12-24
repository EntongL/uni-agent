import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator semantics (verified numerically on the target runtime):
#   mask = torch.isneginf(x)          # bool, True exactly where element == -inf
#   out  = nn.Sigmoid()(mask)         # float32
#   out[i] == sigmoid(1.0) ~= 0.7310585975646973  where x[i] == -inf
#   out[i] == sigmoid(0.0) == 0.5                    otherwise
# We reproduce this elementwise in Triton.  Detecting -inf without a host-side
# -inf constant: an IEEE-754 float v is -inf iff  (v == v)  AND  (v < -FLT_MAX),
# because -inf is ordered below every finite value while no finite value or NaN
# satisfies both predicates.


@triton.jit
def _isneginf_sigmoid_kernel(X, OUT, total, BS: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BS + tl.arange(0, BS)
    msk = idx < total
    # Load as the source element type then widen to fp32 for the comparisons.
    xv = tl.load(X + idx, mask=msk, other=0.0).to(tl.float32)

    NEG_FLT_MAX = -3.4028234663852886e+38  # -(float)FLT_MAX
    isneg_inf = (xv == xv) & (xv < NEG_FLT_MAX)   # exact -inf predicate

    # bool mask widened to fp scalar z in {0,1}; sigmoid(z) = 1/(1+exp(-z)).
    z = tl.where(isneg_inf, 1.0, 0.0)
    sig = 1.0 / (1.0 + tl.exp(-z))

    tl.store(OUT + idx, sig, mask=msk)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        src = x.contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        total = src.numel()
        if total == 0:
            return out

        BS = 1024
        grid = (triton.cdiv(total, BS),)
        _isneginf_sigmoid_kernel[grid](src, out, total, BS=BS)
        return out
