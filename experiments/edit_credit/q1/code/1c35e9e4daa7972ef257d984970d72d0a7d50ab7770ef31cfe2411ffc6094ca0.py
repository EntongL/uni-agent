import torch
import triton
import triton.language as tl


@triton.jit
def _amin_minimum_kernel(
    x_ptr, out_ptr,
    R, C,
    BLOCK_C: tl.constexpr, BLOCK: tl.constexpr,
):
    # Row-major 2D tensor x of shape (R, C); reduction (sort/amin) dim is the
    # last axis (contiguous, stride 1).  batch rows = R, cols = C.
    #   x[i, j]  ->  x_ptr[i * C + j]
    #
    # Reference operator:
    #   sorted, _ = torch.sort(x, dim=last)
    #   min_val   = torch.amin(sorted, dim=last)   == row-wise min of x
    #   return    = torch.minimum(x, min_val[...])
    # Since every element x[i,j] >= min(x[i,:]), the clamp is the identity and
    # the result equals x.  We still compute the row min in Triton and apply
    # tl.minimum, keeping the operator's reduction in the kernel.
    row = tl.program_id(0)
    base = row * C
    total = R * C

    # --- Phase 1: row min over the reduction (last) dim (matches torch.amin) ---
    offs_c = tl.arange(0, BLOCK_C)
    acc = tl.full((BLOCK_C,), float("inf"), dtype=x_ptr.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK_C):
        offs = c0 + offs_c
        vals = tl.load(x_ptr + base + offs, mask=offs < C, other=float("inf"))
        acc = tl.minimum(acc, vals)
    min_val = tl.min(acc, axis=0)

    # --- Phase 2: torch.minimum(x, min_val) over the whole row (flat 1D) ---
    # Partition the flat row space by (g // C == row); use a 1D tl.where (no
    # broadcasted & ) to avoid the NPU broadcasted-mask issue.  result == xrow.
    offs = tl.arange(0, BLOCK)
    for p0 in tl.range(0, total, BLOCK):
        g = p0 + offs
        m = g < total
        r = g // C
        xrow = tl.load(x_ptr + g, mask=m, other=0.0)
        res = tl.where(r == row, tl.minimum(xrow, min_val), xrow)
        tl.store(out_ptr + g, res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape  # R = batch rows, C = reduction (sort/amin) dim (last axis)
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        BLOCK = 1024
        _amin_minimum_kernel[(R,)](
            x, out, R, C,
            BLOCK_C=BLOCK_C, BLOCK=BLOCK,
        )
        return out
