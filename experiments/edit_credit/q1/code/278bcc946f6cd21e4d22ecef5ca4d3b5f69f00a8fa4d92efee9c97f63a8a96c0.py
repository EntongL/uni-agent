import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flat_first_argmax_kernel(X, OUT, n, BS: tl.constexpr):
    offs = tl.arange(0, BS)
    m = offs < n
    v = tl.load(X + offs, mask=m, other=float("-inf"))
    mx = tl.max(v)
    eq = (v == mx) & m
    sentinel = BS
    first = tl.min(tl.where(eq, offs, tl.full((BS,), sentinel, dtype=offs.dtype)))
    tl.store(OUT, first.to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, squeeze_dims):
        super().__init__()
        self.squeeze_dims = squeeze_dims

    def forward(self, x):
        n = int(x.nelement())
        out = torch.empty((), dtype=torch.int64, device=x.device)
        BS = int(triton.next_power_of_2(max(n, 1)))
        _flat_first_argmax_kernel[(1,)](x, out, n, BS=BS)
        return out
