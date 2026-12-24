import torch
import triton
import triton.language as tl


@triton.jit
def _isin_mask_kernel(
    x_ptr, values_ptr, out_ptr,
    NX, NY, NV,
    BX: tl.constexpr, BY: tl.constexpr, BV: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_i = pid * BX + tl.arange(0, BX)   # column index into x
    offs_j = tl.arange(0, BY)              # row index into y

    x_mask = offs_i < NX
    x_vals = tl.load(x_ptr + offs_i, mask=x_mask, other=0)          # [BX]

    v_offs = tl.arange(0, BV)
    v_mask = v_offs < NV
    v_vals = tl.load(values_ptr + v_offs, mask=v_mask, other=0)     # [BV]

    match = (x_vals[:, None] == v_vals[None, :])                    # [BX, BV]
    in_set = tl.max(tl.where(match, 1, 0), axis=1)                  # [BX]
    res = (in_set == 1)                                             # [BX]

    out_offs = offs_j[:, None] * NX + offs_i[None, :]
    out_mask = x_mask[None, :]
    tl.store(out_ptr + out_offs, res[None, :], mask=out_mask)


@triton.jit
def _isin_indices_kernel(
    x_ptr, values_ptr, out_ptr,
    NX, NV,
    BV: tl.constexpr,
):
    i = tl.program_id(0)
    x_val = tl.load(x_ptr + i)

    v_offs = tl.arange(0, BV)
    v_mask = v_offs < NV
    v_vals = tl.load(values_ptr + v_offs, mask=v_mask, other=0)     # [BV]

    eq = (v_vals == x_val)                                          # [BV]
    eq = tl.where(v_mask, eq, False)
    idx = tl.where(eq, v_offs, BV)                                  # [BV]
    j = tl.min(idx, axis=0)                                         # scalar
    any_eq = tl.max(eq.to(tl.int32), axis=0) > 0                    # scalar bool

    tl.store(out_ptr + i, tl.where(any_eq, j, -1))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        NX = x.shape[0]
        NY = y.shape[0]
        NV = values.shape[0]
        dev = x.device

        BV = triton.next_power_of_2(NV)
        BY = triton.next_power_of_2(NY)
        BX = 16

        mask = torch.empty((NY, NX), device=dev, dtype=torch.bool)
        _isin_mask_kernel[(triton.cdiv(NX, BX),)](x, values, mask, NX, NY, NV, BX=BX, BY=BY, BV=BV)

        indices = torch.empty((NX,), device=dev, dtype=torch.int64)
        _isin_indices_kernel[(NX,)](x, values, indices, NX, NV, BV=BV)

        return [mask, indices]
