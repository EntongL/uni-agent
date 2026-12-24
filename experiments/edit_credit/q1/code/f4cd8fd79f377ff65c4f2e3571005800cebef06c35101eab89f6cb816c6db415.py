import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    # Reduce the input to a scalar product and take torch.argmax of that scalar.
    # The product uses prod(x) = exp(sum(log x)) over a masked block (masked
    # lanes and x <= 0, where log is undefined, contribute the identity 1.0).
    # torch.argmax of a 0-dim tensor has the lone element as the first
    # occurrence of the maximum, so the index is 0.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=1.0)
    safe = tl.where(x > 0.0, x, 1.0)
    prod = tl.exp(tl.sum(tl.log(safe), axis=0))
    best = prod
    idx = 0
    tl.store(OUT, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        device = x.device
        x = x.contiguous()
        n = x.numel()

        out = torch.empty((), dtype=torch.int64, device=device)
        if n == 0:
            # Degenerate empty input: no elements to reduce over.
            out.fill_(0)
            return out

        BLOCK = 1024
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK_SIZE=BLOCK)
        return out
