import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr,
    out_ptr,
    n,          # number of rows in input x
    repeats,    # repeat factor along dim 0
    shifts,     # roll shift along dim 0
    BLOCK: tl.constexpr,
):
    # Output row r comes from input row:
    #   src = (r - shifts) mod (n * repeats)
    # and input row i occupies output rows [i*repeats, (i+1)*repeats)
    # so input_row = src // repeats.
    r = tl.program_id(0)
    if r >= n * repeats:
        return
    total = n * repeats
    src = r - shifts
    src = tl.where(src < 0, src + total, src)
    src = tl.where(src >= total, src - total, src)
    in_row = src // repeats
    val = tl.load(x_ptr + in_row)
    tl.store(out_ptr + r, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super().__init__()
        self.repeats = repeats
        self.shifts = shifts
        self.dimensions = dimensions

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[self.dimensions]
        total = n * self.repeats
        out = torch.empty((total,), dtype=x.dtype, device=x.device)
        _repeat_interleave_roll_kernel[(total,)](
            x,
            out,
            n,
            self.repeats,
            self.shifts,
            BLOCK=1,
        )
        return out
