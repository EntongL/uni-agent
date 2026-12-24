import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, R, C, D, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the diagonal x[i, i] for i in [0, D).
    # Row stride in elements is C (contiguous 2D tensor).
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    # address of x[i, i] = base + i * C + i = base + i * (C + 1)
    ptrs = X + offs * (C + 1)
    vals = tl.load(ptrs, mask=mask, other=0.0)
    s = tl.sum(vals, axis=0)
    mean = s / D.to(vals.dtype)
    tl.store(OUT, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x.contiguous()
        R = x2.shape[0]
        C = x2.shape[1]
        D = min(R, C)
        out = torch.empty((), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = max(16, triton.next_power_of_2(max(1, D)))
        _diag_mean_kernel[(1,)](x2, out, R, C, D, BLOCK_SIZE=BLOCK_SIZE)
        return out
