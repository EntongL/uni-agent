import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    y_ptr, values_ptr, out_ptr,
    NX, NY, NV,
    BLOCK_N: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # Each program handles one row i of the (NY, NX) result.
    i = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    offs_v = tl.arange(0, BLOCK_V)
    mask_n = offs_n < NX
    mask_v = offs_v < NV

    # isin(y[i], values), broadcast across the row (NX columns).
    y_val = tl.load(y_ptr + i)                                        # scalar
    vals = tl.load(values_ptr + offs_v, mask=mask_v, other=0)         # [BLOCK_V]
    cmp = (y_val == vals) & mask_v                                    # [BLOCK_V]
    isin_row = tl.max(cmp.to(tl.int32), axis=0).to(tl.int1)           # scalar
    row = tl.broadcast_to(isin_row[None], (BLOCK_N,))                 # [BLOCK_N]

    out_ptrs = out_ptr + i * NX + offs_n
    tl.store(out_ptrs, row, mask=mask_n)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        y = y.contiguous()
        values = values.contiguous()
        NX = x.numel()
        NY = y.numel()
        NV = values.numel()
        out = torch.empty((NY, NX), dtype=torch.bool, device=x.device)

        BLOCK_N = triton.next_power_of_2(NX)
        BLOCK_V = triton.next_power_of_2(NV)

        _meshgrid_isin_kernel[(NY,)](
            y, values, out, NX, NY, NV,
            BLOCK_N=BLOCK_N, BLOCK_V=BLOCK_V,
        )
        return out
