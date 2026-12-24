import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(x_ptr, out_ptr, R, N: tl.constexpr, REP: tl.constexpr):
    # x is (N, R). Sort each column ascending, then repeat_interleave each
    # element REP times along dim 0 -> out (N*REP, R).
    col = tl.program_id(0)
    offs = tl.arange(0, N)
    vals = tl.load(x_ptr + offs * R + col)
    sorted_vals = tl.sort(vals)
    i = tl.arange(0, N)
    r = tl.arange(0, REP)
    out_rows = i[:, None] * REP + r[None, :]
    out_vals = sorted_vals[:, None] + tl.zeros((1, REP), dtype=sorted_vals.dtype)
    tl.store(out_ptr + out_rows * R + col, out_vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, R = x.shape
        REP = self.repeat_interleave_dimensions
        out = torch.empty((N * REP, R), dtype=x.dtype, device=x.device)
        grid = (R,)
        _sort_repeat_interleave_kernel[grid](x, out, R, N=N, REP=REP)
        return out
