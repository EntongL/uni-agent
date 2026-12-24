import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_two_pass_kernel(X, OUT_MEAN, OUT_VAR, N, BLOCK_SIZE: tl.constexpr):
    """Compute population mean and variance; store scalars into OUT_MEAN/OUT_VAR."""
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < N
    x = tl.load(X + block, mask=mask, other=0.0).to(tl.float64)

    # Pass 1: mean
    mean = tl.sum(x, axis=0) / N

    # Pass 2: population variance
    d = x - mean
    var = tl.sum(d * d, axis=0) / N

    tl.store(OUT_MEAN + 0, tl.cast(mean, X.dtype.element_ty))
    tl.store(OUT_VAR + 0, tl.cast(var, X.dtype.element_ty))


@triton.jit
def _all_scalar_kernel(VAL, OUT):
    """torch.all on a single scalar: True iff the value is nonzero."""
    v = tl.load(VAL + 0)
    b = (v != 0).to(tl.int1)
    tl.store(OUT + 0, b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        dev = x.device
        N = x.numel()
        x_flat = x.reshape(-1)

        mean_t = torch.empty((), dtype=x.dtype, device=dev)
        var_t = torch.empty((), dtype=x.dtype, device=dev)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _std_two_pass_kernel[grid](x_flat, mean_t, var_t, N, BLOCK_SIZE=BLOCK_SIZE)

        out = torch.empty((), dtype=torch.bool, device=dev)
        _all_scalar_kernel[(1,)](var_t, out)
        return out
