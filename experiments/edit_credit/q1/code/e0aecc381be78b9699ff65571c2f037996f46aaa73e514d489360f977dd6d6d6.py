import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, N, C, L, BLOCK_L: tl.constexpr):
    # X shape: (N, C, L), logsoftmax over dim=1 (C), then abs
    # Grid: (N,)
    row = tl.program_id(0)
    base = row * C * L

    for l0 in range(0, L, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L

        # Load all C rows for this block of L
        # Use a generic loop over C
        # Find max across C
        cmax = tl.full([BLOCK_L], float('-inf'), dtype=tl.float32)
        for c in range(C):
            xc = tl.load(X + base + c * L + offs_l, mask=mask_l, other=float('-inf'))
            cmax = tl.maximum(cmax, xc)

        # Compute sum of exp(x - max) across C
        csum = tl.zeros([BLOCK_L], dtype=tl.float32)
        for c in range(C):
            xc = tl.load(X + base + c * L + offs_l, mask=mask_l, other=float('-inf'))
            csum += tl.exp(xc - cmax)

        log_denom = tl.log(csum)

        # Store abs(logsoftmax)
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
            x2, out, N, C, L, BLOCK_L=BLOCK_L
        )
        return out.reshape(shape)
