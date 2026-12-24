import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    # detect +/-inf without tl.isinf: inf*inf == inf (finite/nan never equal inf)
    xinf = (x * x) == float("inf")
    pos_inf = tl.max(tl.where(xinf & (x > 0), 1, 0), axis=0)
    neg_inf = tl.max(tl.where(xinf & (x < 0), 1, 0), axis=0)
    fin = tl.where(xinf, float("-inf"), x)
    m = tl.max(fin, axis=0)

    # finite row: numerically stable logsumexp
    e = tl.exp(fin - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    lse = m + tl.log(s)

    # mixed inf in the row -> NaN (torch logsumexp semantics)
    if (pos_inf & neg_inf) == 1:
        val = float("nan")
    elif pos_inf == 1:
        val = float("inf")
    elif neg_inf == 1:
        val = float("-inf")
    else:
        val = lse

    # isinf: true only for +/-inf (nan/finite -> false)
    is_inf = (val * val) == float("inf")
    tl.store(OUT + row, is_inf)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = _next_pow2(N)
        _logsumexp_isinf_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
