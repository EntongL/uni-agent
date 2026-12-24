import torch
import triton
import triton.language as tl


@triton.jit
def _nansum_groups_1d_kernel(
    x_ptr,
    out_ptr,
    n,
    reps,
    BLOCK: tl.constexpr,
):
    # 1-D, dim=0: out[g] = nansum over k in [0, reps) of x[g * reps + k]
    g = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < reps
    vals = tl.load(x_ptr + g * reps + offs, mask=mask, other=0.0)
    vals = tl.where(vals != vals, 0.0, vals)  # nansum: nan -> 0
    tl.store(out_ptr + g, tl.sum(vals, axis=0))


@triton.jit
def _nansum_groups_2d_kernel(
    x_ptr,
    out_ptr,
    rows,
    cols,
    reps,
    dim,
    BLOCK: tl.constexpr,
):
    # x: [rows, cols]
    # dim=1: out[r, c] = nansum over k in [0, reps) of x[r, c + k]
    # dim=0: out[r, c] = nansum over k in [0, reps) of x[r + k, c]
    r = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    mask = offs < reps
    if dim == 1:
        vals = tl.load(x_ptr + r * cols + c * reps + offs, mask=mask, other=0.0)
    else:
        vals = tl.load(x_ptr + (r * reps + offs) * cols + c, mask=mask, other=0.0)
    vals = tl.where(vals != vals, 0.0, vals)  # nansum: nan -> 0
    tl.store(out_ptr + r * cols + c, tl.sum(vals, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, dim):
        super().__init__()
        self.repeats = repeats
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        reps = self.repeats
        ndim = x.dim()

        if ndim == 1:
            # 1-D tensor: only axis is dim 0 -> reduce groups of reps along it
            n = x.shape[0]
            out = torch.empty((n // reps,), dtype=x.dtype, device=x.device)
            BLOCK = max(1, triton.next_power_of_2(reps))
            _nansum_groups_1d_kernel[(n // reps,)](
                x, out, n, reps, BLOCK=BLOCK, num_warps=1,
            )
            return out

        # 2-D: reduce along self.dim (matches reference semantics)
        rows = x.shape[0]
        cols = x.shape[1]
        dim = self.dim
        if dim == 1:
            out_rows, out_cols = rows, cols // reps
        else:
            out_rows, out_cols = rows // reps, cols
        out = torch.empty((out_rows, out_cols), dtype=x.dtype, device=x.device)
        BLOCK = max(1, triton.next_power_of_2(reps))
        _nansum_groups_2d_kernel[(out_rows, out_cols)](
            x, out, rows, cols, reps, dim, BLOCK=BLOCK, num_warps=1,
        )
        return out
