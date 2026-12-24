import torch
import triton
import triton.language as tl


@triton.jit
def _tril_clamp_min_kernel(
    x_ptr,
    out_ptr,
    diagonal,
    min_val,
    R,               # rows of the trailing matrix
    C,               # cols of the trailing matrix
    plane_elems,     # R * C
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Each program handles one (BLOCK_R x BLOCK_C) tile of ONE trailing matrix plane.
    # The flattened element index encodes plane-major order: plane = idx // plane_elems.
    # We index planes implicitly through the 2D pointer offset within a plane plus the
    # per-plane base derived from a scalar plane id passed via the row/col program mapping.
    # Here we launch a 3-D grid: (tiles_r, tiles_c, num_planes).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    plane = tl.program_id(2)

    rm = pid_m * BLOCK_R + tl.arange(0, BLOCK_R)
    rn = pid_n * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_r = rm < R
    mask_n = rn < C
    mask2d = mask_r[:, None] & mask_n[None, :]

    off = plane * plane_elems + rm[:, None] * C + rn[None, :]

    # torch.tril(x, k) keeps element (i, j) where i - j >= -k  <=>  i >= j - k.
    tril_mask = (rm[:, None] >= rn[None, :] - diagonal)

    # Step 1: tril  (upper triangle -> 0)
    raw = tl.load(x_ptr + off, mask=mask2d, other=0.0)
    trilv = tl.where(tril_mask & mask2d, raw, 0.0)

    # Step 2: clamp_min  (elementwise max with min_val), matching reference ordering.
    res = tl.maximum(trilv, min_val)

    tl.store(out_ptr + off, res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, size: tuple, diagonal: int = 0, min_val: float = 0.0):
        super().__init__()
        self.size = size
        self.diagonal = diagonal
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = list(x.shape)
        R = int(shape[-2])
        C = int(shape[-1])
        plane_elems = R * C
        num_planes = int(x.numel()) // plane_elems  # product of leading batch dims (1 for 2-D)

        out = torch.empty_like(x)

        BLOCK_R = 16
        BLOCK_C = 16
        grid_m = triton.cdiv(R, BLOCK_R)
        grid_n = triton.cdiv(C, BLOCK_C)

        _tril_clamp_min_kernel[(grid_m, grid_n, num_planes)](
            x, out,
            self.diagonal, self.min_val,
            R, C,
            plane_elems,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
        )
        return out
