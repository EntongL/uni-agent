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
    row = tl.program_id(0)
    base = row * C

    # --- Phase 1: row min over the reduction (last) dim (matches torch.amin) ---
    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C
    acc = tl.full((BLOCK_C,), float("inf"), dtype=x_ptr.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        offs = c0 + offs_c
        vals = tl.load(x_ptr + base + offs, mask=offs < C, other=float("inf"))
        acc = tl.minimum(acc, vals)
    min_val = tl.min(acc, axis=0)

    # --- Phase 2: torch.minimum(x, min_val) over the whole row (flat 1D) ---
    offs = tl.arange(0, BLOCK_R)
    for r0 in tl.range(0, R, BLOCK_R):
        g = r0 + offs
        m = g < R
        idx = g * C + base
        xrow = tl.load(x_ptr + idx, mask=m[:, None] & c_mask[None, :], other=float("inf"))
        res = tl.minimum(xrow, min_val)
        tl.store(out_ptr + idx, res, mask=m[:, None] & c_mask[None, :])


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
