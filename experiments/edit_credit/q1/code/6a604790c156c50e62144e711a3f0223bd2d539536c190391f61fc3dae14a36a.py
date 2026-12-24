import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr,
    out_ptr,
    orig_dim,
    out_dim,
    repeats,
    shift,
    total,
    BLOCK: tl.constexpr,
):
    # Output layout: (out_dim,) where out_dim = orig_dim * repeats.
    # Each output position o corresponds to repeated element orig_dim - 1 - o // repeats
    # (repeats of each element laid out contiguously, last original element first).
    # roll(shift) means out[o] = x_rep[(o - shift) % out_dim].
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        o = start + tl.arange(0, BLOCK)
        mask = o < total
        src = (o - shift) % out_dim
        x_idx = (orig_dim - 1) - src // repeats
        xv = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
        tl.store(out_ptr + o, xv, mask=mask)


def _repeat_interleave_roll(x, repeats, shift, dim):
    x = x.reshape(x.shape[:dim] + (1,) + x.shape[dim:])
    x = x.expand(x.shape[:dim] + (repeats,) + x.shape[dim:])
    out_dim = x.shape[dim] * repeats
    out = torch.empty_like(x)
    total = out.numel()
    BLOCK = 1024
    grid = (256,)
    _repeat_interleave_roll_kernel[grid](
        x, out, x.shape[dim], out_dim, repeats, shift, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super(ModelNew, self).__init__()
        self.repeats = int(repeats)
        self.shifts = int(shifts)
        self.dimensions = int(dimensions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _repeat_interleave_roll(x, self.repeats, self.shifts, self.dimensions)
