import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _isin_add_kernel(X, E, C, OUT, N, NE, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    c = tl.load(C + offs, mask=mask, other=0.0)

    # isin(x, elements): for each x, does any element equal it?
    eidx = tl.arange(0, BLOCK_SIZE)
    emask = eidx < NE
    e = tl.load(E + eidx, mask=emask, other=0.0)
    eq = (x[:, None] == e[None, :])
    in_set = tl.max(tl.where(emask[None, :], eq, 0), axis=1)

    # Reference: mask = isin(x, elements); x = x + constant; return x.
    # The returned value is x + constant (mask is computed but unused).
    res = x + c
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self.constant = nn.Parameter(torch.randn(input_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        NE = self.elements.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isin_add_kernel[grid](x, self.elements, self.constant, out, N, NE,
                               BLOCK_SIZE=BLOCK_SIZE)
        return out
