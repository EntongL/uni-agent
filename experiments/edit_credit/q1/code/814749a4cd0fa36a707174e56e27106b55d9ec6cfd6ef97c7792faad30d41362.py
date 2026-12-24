import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_and_kernel(X, ELEM, OUT,
                     total, E,
                     BLOCK_MN: tl.constexpr, E_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_MN + tl.arange(0, BLOCK_MN)
    mask_x = offs < total
    x_val = tl.load(X + offs, mask=mask_x, other=0.0)

    e_offs = tl.arange(0, E_BLOCK)
    mask_e = e_offs < E
    e_val = tl.load(ELEM + e_offs, mask=mask_e, other=float("-inf"))

    # x_val[:, None] == e_val[None, :]  ->  [BLOCK_MN, E_BLOCK]
    cmp = (x_val[:, None] == e_val[None, :]) & mask_e[None, :]
    is_in = tl.max(cmp.to(tl.int32), axis=1) > 0
    is_one = x_val == 1.0
    res = (is_one & is_in).to(tl.int1)
    tl.store(OUT + offs, res, mask=mask_x)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        x = x.contiguous()
        eflat = self.elements.contiguous().view(-1)
        M, N = x.shape
        total = M * N
        E = eflat.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_MN = 128
        E_BLOCK = triton.next_power_of_2(max(E, 1))
        grid = (triton.cdiv(total, BLOCK_MN),)
        _isin_and_kernel[grid](x, eflat, out, total, E,
                               BLOCK_MN=BLOCK_MN, E_BLOCK=E_BLOCK)
        return out
