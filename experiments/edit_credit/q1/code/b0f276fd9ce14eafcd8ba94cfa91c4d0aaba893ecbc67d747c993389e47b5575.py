import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    NX, NY, NV,
    BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # Each program handles one row i of the (NY, NX) result.
    i = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    offs_v = tl.arange(0, BLOCK_V)
    mask_n = offs_n < NX
    mask_v = offs_v < NV

    # grid_x[i, j] = x[j]; the isin test only depends on the column j.
    x_vals = tl.load(x_ptr + offs_n, mask=mask_n, other=0)            # [BLOCK_N]
    vals = tl.load(values_ptr + offs_v, mask=mask_v, other=0)         # [BLOCK_V]

    # x[j] == values[v] for every v, then OR over v -> isin per column j.
    cmp = x_vals[:, None] == vals[None, :]                            # [BLOCK_N, BLOCK_V]
    cmp = tl.where(mask_v[None, :], cmp, False)                       # ignore OOB values
    isin_col = tl.max(cmp.to(tl.int32), axis=1).to(tl.int1)           # [BLOCK_N]

    out_ptrs = out_ptr + i * NX + offs_n
    tl.store(out_ptrs, isin_col, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        values = values.contiguous()
        NX = x.numel()
        NY = y.numel()
        NV = values.numel()
        out = torch.empty((NY, NX), dtype=torch.bool, device=x.device)

        BLOCK_N = triton.next_power_of_2(NX)
        BLOCK_V = triton.next_power_of_2(NV)

        _meshgrid_isin_kernel[(NY,)](
            x, values, out, NX, NY, NV,
            BLOCK_N=BLOCK_N, BLOCK_V=BLOCK_V,
        )
        return out
