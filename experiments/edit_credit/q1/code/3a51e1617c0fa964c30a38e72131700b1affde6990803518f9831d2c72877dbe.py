import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, C, L, BLOCK_L: tl.constexpr):
    # X shape: (N, C, L), logsoftmax over dim=1 (C), then abs
    # Grid: (N,)
    # Each program handles one row of shape (C, L)
    # C is small (e.g. 3), L can be large (e.g. 4096)
    # Strategy: for each l in [0, L), load C values, compute logsoftmax, store
    # Use vectorized approach: load C rows of length L, compute along C axis

    row = tl.program_id(0)
    # base offset for this row in the flattened (C, L) space
    base = row * C * L

    for l0 in range(0, L, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L

        # Load C rows of BLOCK_L elements each
        # For each c in range(C), load X[base + c*L + offs_l]
        # Since C is small, we'll accumulate
        # We need to compute: for each l, max over c, exp, sum over c, log

        # Load first c=0
        x0 = tl.load(X + base + 0 * L + offs_l, mask=mask_l, other=float('-inf'))
        # Accumulate max and exp sum
        cmax = x0
        csum_exp = tl.exp(x0 - cmax)

        for c in range(1, C):
            xc = tl.load(X + base + c * L + offs_l, mask=mask_l, other=float('-inf'))
            # Update max
            new_max = tl.maximum(cmax, xc)
            # Rescale previous sum_exp
            csum_exp = csum_exp * tl.exp(cmax - new_max) + tl.exp(xc - new_max)
            cmax = new_max

        # logv[c] = x[c] - cmax - log(csum_exp)
        log_denom = tl.log(csum_exp)

        # Store results
        for c in range(C):
            xc = tl.load(X + base + c * L + offs_l, mask=mask_l, other=float('-inf'))
            logv = xc - cmax - log_denom
            out = tl.abs(logv)
            tl.store(Out + base + c * L + offs_l, out, mask=mask_l)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0] * shape[1] if len(shape) == 4 else shape[0]
        C = shape[-2]
        L = shape[-1]
        x2 = x.reshape(N, C, L)
        out = torch.empty_like(x2)
        BLOCK_L = 256
        _logsoftmax_abs_kernel[(N,)](
            x2, out, C, L, BLOCK_L=BLOCK_L
        )
        return out.reshape(shape)
