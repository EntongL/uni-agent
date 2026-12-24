import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_and_kernel(X, EL, OUT, N, E_count,
                     BLOCK_X: tl.constexpr, ELEM_N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    x_mask = offs < N
    x_vals = tl.load(X + offs, mask=x_mask, other=0.0)

    eoffs = tl.arange(0, ELEM_N)
    e_mask = eoffs < E_count
    e_vals = tl.load(EL + eoffs, mask=e_mask, other=float('-inf'))

    # membership: any element equal to x value
    cmp = (x_vals[:, None] == e_vals[None, :])
    cmp = cmp & e_mask[None, :]
    isin_i = tl.max(cmp.to(tl.int32), axis=1)  # (BLOCK_X,)

    x_eq_1 = (x_vals == 1.0)
    result = x_eq_1 & (isin_i != 0)
    tl.store(OUT + offs, result, mask=x_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        x2d = x.reshape(-1)
        N = x2d.numel()
        el = self.elements.reshape(-1)
        E_count = el.numel()
        if E_count < 1:
            E_count = 1
        ELEM_N = _next_pow2(E_count)
        out = torch.empty((N,), dtype=torch.bool, device=x.device)

        BLOCK_X = 128
        grid = (triton.cdiv(N, BLOCK_X),)
        _isin_and_kernel[grid](x2d, el, out, N, E_count,
                               BLOCK_X=BLOCK_X, ELEM_N=ELEM_N)
        return out.reshape(x.shape)
