import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    NX, NY, NV,
    BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # out is (NY, NX); every row equals isin(x, values) because the reference
    # builds grid_x, grid_y = torch.meshgrid(x, y) and then torch.isin(grid_x, values).
    i = tl.program_id(0)  # row index (over NY)

    offs_n = tl.arange(0, BLOCK_N)
    offs_v = tl.arange(0, BLOCK_V)
    mask_n = offs_n < NX
    mask_v = offs_v < NV

    x_vals = tl.load(x_ptr + offs_n, mask=mask_n, other=0)
    v_vals = tl.load(values_ptr + offs_v, mask=mask_v, other=0)

    # isin: element x_i is present in values iff exists j with x_i == values_j.
    eq = (x_vals[:, None] == v_vals[None, :])
    row = tl.max(eq.to(tl.int32), axis=1).to(tl.int1)

    out_ptrs = out_ptr + i * NX + offs_n
    tl.store(out_ptrs, row, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        y = y.reshape(-1)
        values = values.reshape(-1)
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
