import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_and_kernel(
    X, ELEMS, OUT,
    nx, ne,
    BLOCK_X: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    x_base = pid * BLOCK_X
    x_off = x_base + tl.arange(0, BLOCK_X)
    x_mask = x_off < nx

    xv = tl.load(X + x_off, mask=x_mask, other=0.0)

    # eq1: x == 1
    eq1 = (xv == 1.0)

    # isin: exists e in elements such that xv == e
    # loop over elements in blocks
    in_set = tl.zeros((BLOCK_X,), dtype=tl.int1)
    e_start = 0
    while e_start < ne:
        e_off = e_start + tl.arange(0, BLOCK_E)
        e_mask = e_off < ne
        ev = tl.load(ELEMS + e_off, mask=e_mask, other=float('nan'))
        # compare xv (BLOCK_X) vs ev (BLOCK_E)
        cmp = (xv[:, None] == ev[None, :])
        cmp = tl.where(e_mask[None, :], cmp, False)
        in_set = in_set | tl.max(cmp.to(tl.int1), 1)
        e_start += BLOCK_E

    res = eq1 & in_set
    tl.store(OUT + x_off, res, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._nx_total = int(torch.tensor(input_shape).prod().item()) if not isinstance(input_shape, int) else int(input_shape)
        self._ne = int(elements_shape) if isinstance(elements_shape, int) else int(torch.tensor(elements_shape).prod().item())

    def forward(self, x):
        x2 = x.reshape(-1)
        nx = x2.numel()
        ne = self.elements.numel()
        out = torch.empty((nx,), dtype=torch.bool, device=x.device)
        BLOCK_X = 128
        BLOCK_E = 64
        grid = (triton.cdiv(nx, BLOCK_X),)
        _isin_and_kernel[grid](
            x2, self.elements, out,
            nx, ne,
            BLOCK_X=BLOCK_X, BLOCK_E=BLOCK_E,
        )
        return out.reshape(x.shape)


if __name__ == "__main__":
    # quick self test on cpu-mirrored logic not available; just instantiate
    pass
