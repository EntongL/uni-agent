import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, OUT, N, BLOCK: tl.constexpr):
    # Single program computes the full product of all N elements of X.
    # Uses log-space accumulation to stay numerically stable across tiles.
    log_acc = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + offs, mask=mask, other=1.0)
        log_acc += tl.sum(tl.log(vals, 2.0), axis=0)
    prod_val = tl.exp2(log_acc)
    tl.store(OUT, prod_val)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK = max(16, min(1024, triton.next_power_of_2(N)))
        _prod_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        # torch.prod(x) yields a 0-dim tensor; torch.argmax of a 0-dim tensor
        # returns the scalar index 0 (an int64 scalar tensor).
        res = torch.argmax(out)
        return res
