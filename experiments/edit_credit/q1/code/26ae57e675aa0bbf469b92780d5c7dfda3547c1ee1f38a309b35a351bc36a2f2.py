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

    m = tl.max(x, axis=0)
    # exp(x - m) is numerically stable; masked lanes contribute exp(-inf - m).
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    # logsumexp = m + log(s)
    lse = m + tl.log(s)
    # A float is infinite iff it equals +inf or -inf.
    isinf = (lse == float("inf")) | (lse == float("-inf"))
    tl.store(OUT + row, isinf)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, features = x.shape
        out = torch.empty((batch_size,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = _next_pow2(features)
        _logsumexp_isinf_kernel[(batch_size,)](x, out, features, BLOCK_SIZE=BLOCK_SIZE)
        return out
