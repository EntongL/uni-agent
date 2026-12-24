import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr,
    out_ptr,
    orig_len,
    repeats,
    shift,
    total,
    BLOCK: tl.constexpr,
):
    # 1-D operator: out = roll(repeat_interleave(x, repeats), shift)
    # repeat_interleave gives a length-N tensor (N = orig_len * repeats) where
    # element j holds x[j // repeats].
    # roll by shift: out[o] = rep[(o - shift) mod N].
    # So out[o] = x[((o - shift) mod N) // repeats].
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        o = start + tl.arange(0, BLOCK)
        mask = o < total
        src = (o - shift) % total
        x_idx = src // repeats
        xv = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
        tl.store(out_ptr + o, xv, mask=mask)


def _repeat_interleave_roll(x, repeats, shift):
    out = torch.empty((x.numel() * repeats,), dtype=x.dtype, device=x.device)
    total = x.numel() * repeats
    BLOCK = 1024
    grid = (256,)
    _repeat_interleave_roll_kernel[grid](
        x, out, x.numel(), repeats, shift, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super(ModelNew, self).__init__()
        self.repeats = int(repeats)
        self.shifts = int(shifts)
        self.dimensions = int(dimensions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _repeat_interleave_roll(x, self.repeats, self.shifts)
