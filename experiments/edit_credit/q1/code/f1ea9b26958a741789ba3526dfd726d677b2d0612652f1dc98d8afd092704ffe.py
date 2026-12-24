import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, PROD_OUT, IDX_OUT, N, BLOCK: tl.constexpr):
    # Single program computes the full product of all N elements of X and the
    # scalar argmax index of that 0-dim result (which is always 0).
    # Product is accumulated in log-space to stay numerically stable.
    log_acc = 0.0
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        vals = tl.load(X + offs, mask=mask, other=1.0)
        log_acc += tl.sum(tl.log2(vals), axis=0)
    prod_val = tl.exp2(log_acc)
    tl.store(PROD_OUT, prod_val)
    # argmax over a single (0-dim) value is the scalar index 0.
    tl.store(IDX_OUT, 0)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        idx = torch.empty((), device=x.device, dtype=torch.int64)
        BLOCK = triton.next_power_of_2(N)
        if BLOCK < 16:
            BLOCK = 16
        if BLOCK > 1024:
            BLOCK = 1024
        _prod_argmax_kernel[(1,)](x, out, idx, N, BLOCK=BLOCK)
        return idx
