import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(X, Y, FEATURES, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * FEATURES
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < FEATURES

    # max reduction for numerical stability
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)

    # sum of exp(x - m)
    diff = tl.where(mask, x - m, float("-inf"))
    s = tl.sum(tl.exp(diff), axis=0)

    lse = m + tl.log(s)

    # isinf check (matches torch.isinf semantics)
    isinf = (lse == float("inf")) | (lse == float("-inf"))

    tl.store(Y + row, isinf)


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
        batch_size, features = x.shape
        y = torch.empty((batch_size,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = _next_pow2(features)
        _logsumexp_isinf_kernel[(batch_size,)](x, y, features, BLOCK_SIZE=BLOCK_SIZE)
        return y
