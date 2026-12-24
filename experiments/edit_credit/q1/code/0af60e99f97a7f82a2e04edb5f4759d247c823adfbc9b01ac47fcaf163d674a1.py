import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    NX, NY, NV,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_v = tl.arange(0, BLOCK_V)

    mask_m = offs_m < NY
    mask_n = offs_n < NX
    mask_v = offs_v < NV

    # grid_x[i, j] = x[j]; row index i is irrelevant to the isin test.
    x_vals = tl.load(x_ptr + offs_n, mask=mask_n, other=0)            # [BLOCK_N]
    vals = tl.load(values_ptr + offs_v, mask=mask_v, other=0)         # [BLOCK_V]

    # (x[j] == values[v]) for all v, then OR over v -> isin per column j.
    cmp = x_vals[:, None] == vals[None, :]                            # [BLOCK_N, BLOCK_V]
    cmp = tl.where(mask_v[None, :], cmp, False)                       # ignore OOB values
    isin_col = tl.max(cmp.to(tl.int32), axis=1).to(tl.int1)           # [BLOCK_N]

    # result[i, j] = isin_col[j]
    result = tl.broadcast_to(isin_col[None, :], (BLOCK_M, BLOCK_N))

    out_ptrs = out_ptr + offs_m[:, None] * NX + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_m[:, None] & mask_n[None, :])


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

        BLOCK_N = max(triton.next_power_of_2(NX), 1)
        BLOCK_M = max(triton.next_power_of_2(NY), 1)
        BLOCK_V = max(triton.next_power_of_2(NV), 1)

        grid = (triton.cdiv(NY, BLOCK_M), triton.cdiv(NX, BLOCK_N))
        _meshgrid_isin_kernel[grid](
            x, values, out, NX, NY, NV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_V=BLOCK_V,
        )
        return out
