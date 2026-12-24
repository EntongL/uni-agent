import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_any_kernel(Xp, Ep, OUTp, N, M,
                     X_BLOCK: tl.constexpr, E_BLOCK: tl.constexpr):
    # Single program. Compute any(x_i == e_j) over all i in [0,N), j in [0,M).
    # torch.isin(x, elements) with default args == exact value membership;
    # torch.any over that result.
    # Use an int scalar accumulator; no early-break (keep control flow static).
    acc = tl.zeros((), dtype=tl.int32)
    for x0 in tl.range(0, N, X_BLOCK):
        offs_x = x0 + tl.arange(0, X_BLOCK)
        xm = offs_x < N
        xv = tl.load(Xp + offs_x, mask=xm, other=0.0)
        for e0 in tl.range(0, M, E_BLOCK):
            offs_e = e0 + tl.arange(0, E_BLOCK)
            ev = tl.load(Ep + offs_e)
            eq = (xv[:, None] == ev[None, :])
            row_any = tl.max(eq.to(tl.int1), 1)      # [X_BLOCK]
            row_any = row_any & xm.to(tl.int1)
            tile_any = tl.max(row_any.to(tl.int32), 0)  # scalar int32
            acc = acc | tile_any
    tl.store(OUTp, acc)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()

    def forward(self, x, elements):
        x = x.reshape(-1)
        elements = elements.reshape(-1)
        N = x.numel()
        M = elements.numel()
        out = torch.empty((), dtype=torch.int32, device=x.device)
        XB = 32
        EB = 128
        _isin_any_kernel[(1,)](x, elements, out, N, M, X_BLOCK=XB, E_BLOCK=EB)
        return out.to(torch.bool)
