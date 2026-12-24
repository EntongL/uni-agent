import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # Single program reduces the whole (contiguous) input to one scalar mean.
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for i0 in range(0, N, BLOCK):
        mask = (i0 + offs) < N
        vals = tl.load(x_ptr + i0 + offs, mask=mask, other=0.0)
        acc += vals
    s = tl.sum(acc, axis=0)
    m = tl.load(mean_ptr)
    tl.store(out_ptr, s / N + m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.view(-1)
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        _global_mean_kernel[(1,)](
            x, self.mean, out, N,
            BLOCK=BLOCK,
        )
        return out
