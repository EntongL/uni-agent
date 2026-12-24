import torch
import triton
import triton.language as tl


@triton.jit
def _ri_sort_row_kernel(
    x_ptr,
    y_ptr,
    R,
    N,
    NREP,
    x0,
    x1,
    x2,
    y0,
    y1,
    y2,
    BLOCK: tl.constexpr,
):
    # 4-D tensor, repeat_interleave then stable sort along dim 1.
    # For each source row (length R) the sorted output block of R*R elements is
    # "sort the row ascending, then repeat each element R times".  A program
    # owns one (m, c, s) row: it extracts the j-th smallest value by repeated
    # masked-min (first-occurrence removal keeps ties stable), and writes that
    # value to the R repeated positions of rank j.
    pid = tl.program_id(0)
    s = pid % N
    mc = pid // N
    m = mc % NREP
    c = mc // NREP

    src = x_ptr + m * x0 + s * x1 + c * x2
    dst = y_ptr + m * y0 + s * y1 + c * y2  # + (j*R + pos)*y1

    offs = tl.arange(0, BLOCK)
    mask = offs < R
    row = tl.load(src + offs, mask=mask, other=float("inf"))
    pos = tl.arange(0, BLOCK)
    pmask = pos < R

    for j in tl.static_range(BLOCK):
        jv = j < R
        mn = tl.min(row, 0)
        tl.store(dst + (j * R) * y1 + pos, mn, mask=pmask & jv)
        is_min = (row == mn) & mask
        first = is_min & (tl.cumsum(is_min.to(tl.int32), 0) == 1)
        row = tl.where(first, float("inf"), row)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_repeats, sort_dim, sort_stable):
        super().__init__()
        self.repeat_interleave_repeats = repeat_interleave_repeats
        self.sort_dim = sort_dim
        self.sort_stable = sort_stable

    def forward(self, x):
        R = self.repeat_interleave_repeats
        d = self.sort_dim
        if x.dim() == 4 and d == 1 and R <= 64:
            M, S, C, L = x.shape
            x = x.contiguous()
            y = torch.empty((M, S * R, C, L), device=x.device, dtype=x.dtype)
            BLOCK = triton.next_power_of_2(R)
            _ri_sort_row_kernel[(M * S * C,)](
                x, y, R, S, C,
                S * C * L, C * L, L,
                (S * R) * C * L, C * L, L,
                BLOCK=BLOCK,
            )
            return y
        x = torch.repeat_interleave(x, self.repeat_interleave_repeats, dim=self.sort_dim)
        x, _ = torch.sort(x, dim=self.sort_dim, stable=self.sort_stable)
        return x
