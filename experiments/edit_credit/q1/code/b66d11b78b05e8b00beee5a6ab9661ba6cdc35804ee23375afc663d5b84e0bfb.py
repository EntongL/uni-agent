import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    x_ptr,
    out_ptr,
    diagonal,
    min_val,
    R,          # rows of last 2D view
    C,          # cols of last 2D view
    plane_elems,  # R * C, number of elements in one trailing matrix plane
    BATCH_TOTAL,  # product of leading batch dims (may be 1)
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    rm = pid_m * BLOCK_R + tl.arange(0, BLOCK_R)
    rn = pid_n * BLOCK_C + tl.arange(0, BLOCK_C)

    # pointer base for this batch plane
    base = pid_b * plane_elems

    mask_r = rm < R
    mask_n = rn < C
    mask2d = mask_r[:, None] & mask_n[None, :]

    off = base + rm[:, None] * C + rn[None, :]

    # tril mask: keep where (row - col) <= diagonal  =>  row <= col + diagonal
    tril_mask = (rm[:, None] <= rn[None, :] + diagonal)

    keep = mask2d & tril_mask

    xval = tl.load(x_ptr + off, mask=keep, other=0.0)
    xval = tl.maximum(xval, min_val)          # clamp_min
    xval = tl.where(tril_mask, xval, 0.0)     # zero the masked-off (upper) triangle after tril

    tl.store(out_ptr + off, xval, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Determine shape: trailing two dims are the matrix, leading dims are batch.
        shape = list(x.shape)
        if len(shape) == 2:
            R, C = int(shape[0]), int(shape[1])
            BATCH_TOTAL = 1
        else:
            R, C = int(shape[-2]), int(shape[-1])
            BATCH_TOTAL = 1
            for d in shape[:-2]:
                BATCH_TOTAL *= int(d)

        plane_elems = R * C

        out = torch.empty_like(x)

        BLOCK_R = 16
        BLOCK_C = 16

        # Pad grid to cover full R x C per plane.
        grid_m = triton.cdiv(R, BLOCK_R)
        grid_n = triton.cdiv(C, BLOCK_C)

        def grid(args):
            return (grid_m, grid_n, BATCH_TOTAL)

        _tril_clamp_min_kernel[(grid_m, grid_n, BATCH_TOTAL)](
            x, out,
            self.diagonal, self.min_val,
            R, C,
            plane_elems,
            BATCH_TOTAL,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )
        return out
