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

    # grid_x[i, j] = x[i] (out shape (nx, ny): row = x index, col = y index)
    row = offs // ny

    x_val = tl.load(x_ptr + row, mask=offs < total, other=0)

    hit = tl.zeros([BLOCK], dtype=tl.int32)
    for j in range(nv):
        v = tl.load(values_ptr + j)
        hit += (x_val == v).to(tl.int32)

    result = hit > 0
    tl.store(out_ptr + offs, result, mask=offs < total)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.numel()
        ny = y.numel()
        nv = values.numel()

        out = torch.empty((nx, ny), dtype=torch.bool, device=x.device)

        BLOCK = 128
        total = nx * ny
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_isin_kernel[grid](
            x, y, values, out, nx, ny, nv, BLOCK=BLOCK,
        )
        return out
