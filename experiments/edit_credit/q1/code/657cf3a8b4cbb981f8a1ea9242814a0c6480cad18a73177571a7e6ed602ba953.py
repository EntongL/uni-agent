import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigadd(X, P, OUT, N, x_rep, p_rep, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = off < N
    # when a source has length 1 (broadcast) its flat index is always 0;
    # otherwise it tracks the output offset.
    xi = off * (1 - x_rep)
    pi = off * (1 - p_rep)
    xv = tl.load(X + xi, mask=mask)
    pv = tl.load(P + pi, mask=mask)
    r = tl.sigmoid(xv) + pv
    tl.store(OUT + off, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, parameter_size):
        super().__init__()
        self.param = nn.Parameter(torch.randn(parameter_size))

    def forward(self, x):
        xf = x.reshape(-1)
        pf = self.param.reshape(-1)
        NX = xf.numel()
        NP = pf.numel()
        if NX == NP:
            N = NX
        elif NX == 1:
            N = NP
        elif NP == 1:
            N = NX
        else:
            # fall back to elementwise on the larger, matching reference broadcast
            # semantics for contiguous 1D is max when one is 1; guard otherwise.
            N = NX

        x_rep = 1 if (NX == 1 and N != 1) else 0
        p_rep = 1 if (NP == 1 and N != 1) else 0

        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _sigadd[grid](xf, pf, out, N, x_rep, p_rep, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
