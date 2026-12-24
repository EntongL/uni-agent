import torch
import triton
import triton.language as tl


@triton.jit
def _sort_segments_kernel(
    x_ptr, sorted_ptr,
    M, N,
    M_CONST: tl.constexpr,
    SEG: tl.constexpr,
):
    # one program per (column, row-segment); SEG divides M
    seg = tl.program_id(0)
    col = tl.program_id(1)
    seg_start = seg * SEG
    local = tl.arange(0, SEG)
    rows = seg_start + local
    seg_vals = tl.load(x_ptr + rows * N + col)
    # count, over the whole column, how many values are strictly smaller,
    # plus ties resolved by row order (stable, matches torch.sort)
    all_rows = tl.arange(0, M_CONST)
    all_vals = tl.load(x_ptr + all_rows * N + col)
    less = tl.sum((all_vals[None, :] < seg_vals[:, None]).to(tl.int32), axis=1)
    tie = tl.sum(((all_vals[None, :] == seg_vals[:, None]) &
                  (all_rows[None, :] <= rows[:, None])).to(tl.int32), axis=1)
    rank = less + tie - 1
    tl.store(sorted_ptr + rank * N + col, seg_vals)


@triton.jit
def _repeat_segments_kernel(
    sorted_ptr, out_ptr,
    M, N,
    REP: tl.constexpr,
    SEG: tl.constexpr,
):
    # one program per (column, output-row-segment); SEG divides M * REP
    seg = tl.program_id(0)
    col = tl.program_id(1)
    seg_start = seg * SEG
    local = tl.arange(0, SEG)
    out_rows = seg_start + local
    src_row = out_rows // REP
    vals = tl.load(sorted_ptr + src_row * N + col)
    tl.store(out_ptr + out_rows * N + col, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        M, N = x.shape
        rep = self.repeat_interleave_dimensions
        total_out = M * rep
        sorted_buf = torch.empty((M, N), device=x.device, dtype=x.dtype)
        out = torch.empty((total_out, N), device=x.device, dtype=x.dtype)
        SEG_M = 16
        _sort_segments_kernel[(M // SEG_M, N)](
            x, sorted_buf, M, N, M_CONST=M, SEG=SEG_M,
        )
        SEG_OUT = 16
        _repeat_segments_kernel[(total_out // SEG_OUT, N)](
            sorted_buf, out, M, N, REP=rep, SEG=SEG_OUT,
        )
        return out
