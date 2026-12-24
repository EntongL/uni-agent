import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, n, BLOCK_SIZE: tl.constexpr):
    # Single-program kernel over the whole (contiguous) tensor.
    #
    # The reference computes torch.prod(x) -> a 0-dim scalar tensor, then
    # torch.argmax on that scalar tensor.  argmax of a single-element tensor is
    # always 0, and torch.prod's default is a 0-dim result.  We compute the
    # scalar product here (exp(sum(log(x))), matching the positive inputs) and
    # write the argmax index of the resulting 1-element scalar.
    acc = 0.0
    for start in range(0, n, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        x = tl.load(X + offs, mask=mask, other=1.0)
        pos = x > 0
        acc += tl.sum(tl.where(pos, tl.log(x), 0.0), axis=0)
    prod_val = tl.exp(acc)
    idx = tl.argmax(tl.full((1,), prod_val, tl.float32), axis=0)
    tl.store(OUT, idx)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        dev = x.device

        out = torch.empty(1, dtype=torch.int64, device=dev)
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK_SIZE=1024)
        return out[0]
