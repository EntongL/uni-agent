import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, N, BLOCK: tl.constexpr):
    acc = tl.full((BLOCK,), 1.0, dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        acc = acc * tl.load(X + idx, mask=mask, other=1.0)
    tl.store(OUT, tl.prod(acc, axis=0))


@triton.jit
def _argmax_kernel(V, OUT):
    tl.store(OUT, tl.argmax(V, axis=0))


def _launch(x):
    x = x.reshape(-1).contiguous()
    n = x.numel()
    prod_out = torch.empty(1, dtype=torch.float32, device=x.device)
    _prod_kernel[(1,)](x, prod_out, n, BLOCK=128)
    out = torch.empty(1, dtype=torch.int64, device=x.device)
    _argmax_kernel[(1,)](prod_out, out)
    return out.reshape(())


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _launch(x)
