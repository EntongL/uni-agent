import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, R, N, BLOCK: tl.constexpr):
    # x is (N, R). For each column c, sort x[:, c] ascending, then
    # repeat_interleave each element N times along dim 0 -> out (N*N, R).
    # out row = sorted_val[i] * N + r, for i in [0,N), r in [0,N).
    col = tl.program_id(0)
    # load column
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + offs * R + col)
    # sort ascending via tl.sort (returns sorted values)
    sorted_vals = tl.sort(vals)
    # write: for each i, write N copies to rows i*N .. i*N+N-1
    # vectorized: out_row = i*N + r ; out[out_row, col] = sorted_vals[i]
    # We do a 2D store: rows = i*N + r for all i,r -> shape (N, N)
    i = tl.arange(0, N)
    r = tl.arange(0, N)
    out_rows = i[:, None] * N + r[None, :]
    out_vals = sorted_vals[:, None] + tl.zeros((1, N), dtype=sorted_vals.dtype)
    tl.store(out_ptr + out_rows * R + col, out_vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, R = x.shape
        out = torch.empty((N * N, R), dtype=x.dtype, device=x.device)
        grid = (R,)
        _sort_repeat_interleave_kernel[grid](x, out, R, N, BLOCK=N)
        return out
