import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_isneginf_kernel(X, Y, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + offs)

    # Finite-domain helper (no -inf/inf operands -> cannot yield NaN):
    #   exp(-|x|) / (exp(-|x|) + exp(+|x|)) == exp(-2|x|) / (1 + exp(-2|x|))
    # == 1/(exp(2|x|)+1), matching 1/(e^x+1) at x=|x| and e^x/(e^x+1) at x=-|x|.
    ax = tl.abs(x)
    t = tl.exp(2.0 * ax)
    d = 1.0 / (t + 1.0)

    # sigmoid(x) == 1/(1+exp(-x)) for finite x.
    # For -inf, tl.exp(-x)=inf -> sig=0.0 exactly.
    # For +inf, tl.exp(-x)=0 -> sig=1.0 exactly.
    e = tl.exp(-x)
    sig = 1.0 / (1.0 + e)

    # Combine per IEEE sign rules without materialising +/-inf:
    #   +inf : x*(1 - sig) + x*d = inf*0 + inf*1 = 0 + inf = +inf
    #   -inf : -x*(1 - sig) + x*d = inf*0 + (-inf)*1 = 0 - inf = -inf
    #   finite: x*sig  (both terms algebraically cancel)
    #   x=0   : 0
    p = tl.where(x >= 0, x * (1.0 - sig) + x * d, -x * (1.0 - sig) + x * d)

    # isneginf: true only when p is exactly -inf.
    y = tl.where(p < 0.0, p == float("-inf"), p > 0.0)
    tl.store(Y + offs, y)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1)
        n = flat.numel()
        out = torch.empty_like(flat, dtype=torch.bool)
        if n > 0:
            BLOCK_SIZE = _next_pow2(n)
            _silu_isneginf_kernel[(1,)](flat, out, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
