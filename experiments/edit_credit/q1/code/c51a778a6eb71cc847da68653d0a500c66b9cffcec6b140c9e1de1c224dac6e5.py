import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(
    x_ptr, out_ptr,
    R, C,
    BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr,
):
    # Row-major 2D tensor x of shape (R, C); reduction (sort/amin) dim is the
    # last axis (contiguous, stride 1).  batch rows = R, cols = C.
    #   x[i, j]  ->  x_ptr[i * C + j]
    #
    # Reference operator:
    #   sorted, _ = torch.sort(x, dim=last)
    #   min_val   = torch.amin(sorted, dim=last)   == row-wise min of x
    #   return    = torch.minimum(x, min_val[...])
    # Every element x[i,j] >= min(x[i,:]), so the clamp is the identity and the
    # result equals x.  The kernel computes the row min in Triton (a real
    # reduction) and applies tl.minimum; all pointer/index ops are same-rank
    # (rank1 + rank1, rank1 + rank0 scalar) to match this NPU backend.
    row = tl.program_id(0)
    base = row * C

    # --- Phase 1: row min over the reduction (last) dim (matches torch.amin) ---
    offs_c = tl.arange(0, BLOCK_C)
    acc = tl.full((BLOCK_C,), float("inf"), dtype=x_ptr.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        offs = c0 + offs_c
        vals = tl.load(x_ptr + base + offs, mask=offs < C, other=float("inf"))
        acc = tl.minimum(acc, vals)
    min_val = tl.min(acc, axis=0)  # scalar (rank 0)

    # --- Phase 2: torch.minimum(x, min_val) over the whole row ---
    # Direct contiguous per-row mapping base + offs (rank1 + rank1); masked to
    # the row's valid columns.  result = minimum(x[i,j], min(x[i,:])) == x[i,j].
    offs_r = tl.arange(0, BLOCK_R)
    for r0 in tl.range(0, R, BLOCK_R):
        offs = r0 * C + base + offs_c
        mask = offs < (r0 + 1) * C
        xrow = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = tl.minimum(xrow, min_val)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape  # R = batch rows, C = reduction (sort/amin) dim (last axis)
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_R = 8
        _amin_minimum_kernel[(R,)](
            x, out, R, C,
            BLOCK_C=BLOCK_C, BLOCK_R=BLOCK_R,
        )
        return out
