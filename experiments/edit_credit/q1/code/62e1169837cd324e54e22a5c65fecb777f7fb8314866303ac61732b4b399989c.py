import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(
    x_ptr,
    out_ptr,
    n,
    scalar,
    BLOCK: tl.constexpr,
):
    """Elementwise add of a scalar, tiling a flat vector in 256 programs."""
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, vals + scalar, mask=mask)


@triton.jit
def _sort_row_kernel(
    flat_ptr,
    out2d_ptr,
    rows,
    cols,
    BLOCK: tl.constexpr,
):
    """Sort each row (ascending) of a 2D matrix in one program per row.

    Mirrors torch.sort on a 2D tensor (per-row ascending).  Reads the
    flattened buffer written by the add kernel and writes a 2D output.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    vals = tl.load(flat_ptr + row * cols + offs, mask=mask, other=float("inf"))
    vals = tl.sort(vals)
    tl.store(out2d_ptr + row * cols + offs, vals, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        flat = x.view(-1)
        n = flat.numel()

        # 1) scalar add into a flat buffer
        flat_out = torch.empty_like(flat)
        _add_kernel[(256,)](flat, flat_out, n, self.scalar, BLOCK=1024)

        # 2) per-row ascending sort into a 2D output
        BLOCK = max(triton.next_power_of_2(cols), 16)
        out2d = torch.empty_like(x)
        _sort_row_kernel[(rows,)](flat_out, out2d, rows, cols, BLOCK=BLOCK)

        # Return a list of 1D row tensors (same length as the 2D shape),
        # matching the reference's row-wise sort structure.
        return [out2d[r] for r in range(rows)]
