import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                           nx, nv,
                           BLOCK_NX: tl.constexpr, BLOCK_V: tl.constexpr):
    col = tl.program_id(0) * BLOCK_NX
    x_off = col + tl.arange(0, BLOCK_NX)
    x_mask = x_off < nx
    x_val = tl.load(x_ptr + x_off, mask=x_mask, other=0)

    v_off = tl.arange(0, BLOCK_V)
    v_mask = v_off < nv
    vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    match = tl.max(tl.where(vals[None, :] == x_val[:, None], 1, 0), axis=1)
    result = (match != 0).to(out_ptr.dtype.element_ty)

    tl.store(out_ptr + x_off, result, mask=x_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        values = values.contiguous()
        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        out_row = torch.empty((nx,), dtype=x.dtype, device=x.device)

        BLOCK_V = max(16, triton.next_power_of_2(nv))
        BLOCK_NX = max(1, triton.next_power_of_2(nx))

        grid = (triton.cdiv(nx, BLOCK_NX),)
        _meshgrid_isin_kernel[grid](
            x, values, out_row,
            nx, nv,
            BLOCK_NX=BLOCK_NX, BLOCK_V=BLOCK_V,
        )

        return out_row.repeat(ny, 1)
