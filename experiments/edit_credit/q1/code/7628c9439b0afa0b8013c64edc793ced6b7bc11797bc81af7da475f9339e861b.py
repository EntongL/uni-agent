import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(x_ptr, values_ptr, out_ptr,
                           nx, ny, nv,
                           BLOCK_NX: tl.constexpr, BLOCK_NV: tl.constexpr):
    # torch.meshgrid(x, y) with indexing='ij':
    #   grid_x[i, j] = x[i], shape (nx, ny)
    # result[i, j] = (x[i] in values)
    i = tl.program_id(0)

    i_off = i * BLOCK_NX + tl.arange(0, BLOCK_NX)
    i_mask = i_off < nx
    x_vals = tl.load(x_ptr + i_off, mask=i_mask, other=0)

    v_off = tl.arange(0, BLOCK_NV)
    v_mask = v_off < nv
    v_vals = tl.load(values_ptr + v_off, mask=v_mask, other=0)

    match = tl.max(tl.where(x_vals[:, None] == v_vals[None, :], 1, 0), axis=1)
    match_bool = match.to(tl.int8)

    # store across all ny columns for this row block
    j_off = tl.arange(0, BLOCK_NX)
    # we need to store match_bool[i] for each j in [0, ny)
    # loop over j in blocks
    for j_start in range(0, ny, BLOCK_NX):
        j_idx = j_start + tl.arange(0, BLOCK_NX)
        j_mask = j_idx < ny
        # out shape is (nx, ny), row-major: out[i, j] at i * ny + j
        out_off = i_off[:, None] * ny + j_idx[None, :]
        out_mask = i_mask[:, None] & j_mask[None, :]
        tl.store(out_ptr + out_off, match_bool[:, None], mask=out_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        nx = x.shape[0]
        ny = y.shape[0]
        nv = values.shape[0]
        out = torch.empty((nx, ny), dtype=torch.bool, device=x.device)

        BLOCK_NX = 32
        BLOCK_NV = 32

        grid = ((nx + BLOCK_NX - 1) // BLOCK_NX,)
        _meshgrid_isin_kernel[grid](
            x, values, out,
            nx, ny, nv,
            BLOCK_NX=BLOCK_NX, BLOCK_NV=BLOCK_NV,
        )
        return out
