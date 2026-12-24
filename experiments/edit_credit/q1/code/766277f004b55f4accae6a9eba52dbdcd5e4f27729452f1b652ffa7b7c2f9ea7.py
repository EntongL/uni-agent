import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, y_ptr, values_ptr, out_ptr,
    nx, ny, nv,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = nx * ny

    # out is row-major (ny, nx): row = y index, col = x index
    row = offs // nx
    col = offs % nx

    x_val = tl.load(x_ptr + col, mask=offs < total, other=0)
    v = tl.load(values_ptr + tl.arange(0, BLOCK), mask=tl.arange(0, BLOCK) < nv, other=0)

    x_rep = tl.broadcast_to(x_val[:, None], (BLOCK, BLOCK))
    v_rep = tl.broadcast_to(v[None, :], (BLOCK, BLOCK))
    hit = tl.sum((x_rep == v_rep).to(tl.int32), 1) > 0

    tl.store(out_ptr + offs, hit, mask=offs < total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        out = torch.empty((ny, nx), dtype=torch.bool, device=x.device)

        BLOCK = 128
        total = nx * ny
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_isin_kernel[grid](
            x, y, values, out, nx, ny, nv, BLOCK=BLOCK,
        )
        return out
