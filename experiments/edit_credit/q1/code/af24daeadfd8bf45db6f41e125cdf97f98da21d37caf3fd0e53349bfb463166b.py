import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_logical_and_kernel(
    x_ptr,
    elems_ptr,
    out_ptr,
    n_x,
    n_elems,
    BLOCK_X: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_x = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    mask_x = offs_x < n_x

    # Load tile of x values (flattened). x stored row-major; flatten index maps directly.
    x_vals = tl.load(x_ptr + offs_x, mask=mask_x, other=0.0)

    # x == 1 comparison
    eq1 = x_vals == 1.0

    # isin: any element equal to x value. Loop over elements in blocks of BLOCK_E.
    # n_elems is small (64); loop with ceil(n_elems / BLOCK_E) iters.
    isin_acc = tl.zeros((BLOCK_X,), dtype=tl.int1)
    for e0 in tl.range(0, n_elems, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        mask_e = offs_e < n_elems
        e_vals = tl.load(elems_ptr + offs_e, mask=mask_e, other=float("-inf"))
        # broadcast compare: (BLOCK_X, 1) == (1, BLOCK_E) -> (BLOCK_X, BLOCK_E)
        cmp2 = (x_vals[:, None] == e_vals[None, :])
        # zero out invalid element columns so they never contribute
        cmp2 = cmp2 & mask_e[None, :]
        row_any = tl.max(cmp2.to(tl.int8), axis=1).to(tl.int1)
        isin_acc = isin_acc | row_any

    res = eq1 & isin_acc
    res = res & mask_x

    tl.store(out_ptr + offs_x, res, mask=mask_x)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))
        self._input_shape = tuple(input_shape)
        self._elements_shape = tuple(elements_shape)

    def forward(self, x):
        elems = self.elements
        # Flatten x logically; keep output shape identical to x.
        x2d = x.contiguous()
        n_x = x2d.numel()
        n_elems = elems.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        elems_flat = elems.contiguous()

        BLOCK_X = 128
        # pick BLOCK_E to cover elements in one or few iters; n_elems small
        BLOCK_E = max(16, triton.next_power_of_2(n_elems))
        BLOCK_E = min(BLOCK_E, 1024)

        grid = (triton.cdiv(n_x, BLOCK_X),)
        _isin_logical_and_kernel[grid](
            x2d, elems_flat, out,
            n_x, n_elems,
            BLOCK_X=BLOCK_X, BLOCK_E=BLOCK_E,
        )
        return out
