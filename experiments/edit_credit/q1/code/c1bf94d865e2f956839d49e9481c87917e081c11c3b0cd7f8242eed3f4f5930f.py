import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, D, STEP, INV_D, BLOCK_SIZE: tl.constexpr):
    # Single program reduces the diagonal x[i, i] for i in [0, D).
    # Contiguous 2D tensor: address of x[i, i] = base + i * C + i = base + i * STEP.
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    ptrs = X + offs * STEP
    vals = tl.load(ptrs, mask=mask, other=0.0)
    s = tl.sum(vals, axis=0)
    mean = s * INV_D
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
        STEP = C + 1
        inv_d = 1.0 / float(D)
        out = torch.empty((), device=x2.device, dtype=x2.dtype)
        BLOCK_SIZE = max(16, triton.next_power_of_2(max(1, D)))
        _diag_mean_kernel[(1,)](x2, out, D, STEP, inv_d, BLOCK_SIZE=BLOCK_SIZE)
        return out
