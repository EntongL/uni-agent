import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr, out_ptr,
    n,        # number of elements of x along the rolled dim
    repeats,  # repeat factor along the rolled dim
    shifts,   # roll shift along the rolled dim
    BLOCK: tl.constexpr,
):
    # Fused repeat_interleave + roll along the rolled dimension.
    #   repeated[r] = x[r // repeats]              (r in [0, n*repeats))
    #   out[r]      = repeated[(r - shifts) % (n*repeats)]
    # so   out[r]   = x[((r - shifts) % (n*repeats)) // repeats]
    total = n * repeats
    r = tl.program_id(0)
    if r >= total:
        return
    src = r - shifts
    # wrap into [0, total) matching torch.roll negative-index semantics
    src = tl.where(src < 0, src + total, src)
    src = tl.where(src >= total, src - total, src)
    in_idx = src // repeats
    val = tl.load(x_ptr + in_idx)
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
