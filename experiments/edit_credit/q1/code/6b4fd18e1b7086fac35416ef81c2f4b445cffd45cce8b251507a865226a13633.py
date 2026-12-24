import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < features
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    s = tl.sum(tl.exp(x - m), axis=0)
    logsumexp = m + tl.log(s)
    inf = float('inf')
    neg_inf = float('-inf')
    isinf = (logsumexp == inf) | (logsumexp == neg_inf)
    tl.store(out_ptr + row, isinf)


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
