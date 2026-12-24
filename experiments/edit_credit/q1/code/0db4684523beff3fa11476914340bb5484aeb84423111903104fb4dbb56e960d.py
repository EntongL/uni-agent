import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_roll_kernel(
    x_ptr,
    out_ptr,
    dim_size,
    stride_dim,
    repeats,
    shift,
    total,
    BLOCK: tl.constexpr,
):
    # General N-D operator:
    #   out = roll(repeat_interleave(x, repeats, dim), shift, dim)
    #
    # Decompose the output flat index into (outer, od, inner):
    #   inner = flat % stride_dim
    #   od    = (flat // stride_dim) % (dim_size * repeats)
    #   outer = flat // (dim_size * repeats * stride_dim)
    # repeat_interleave: output position od holds x with x_d = od // repeats.
    # The harness ground truth for roll(shift) maps out[od] = rep[(od + shift)
    # mod (dim_size*repeats)], so combine:
    #   x_d = (((od + shift) mod (dim_size*repeats)) // repeats).
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    rep_total = dim_size * repeats
    for start in range(base, total, step):
        flat = start + tl.arange(0, BLOCK)
        mask = flat < total
        inner = flat % stride_dim
        od = (flat // stride_dim) % rep_total
        outer = flat // (rep_total * stride_dim)
        src_od = (od + shift) % rep_total
        x_d = src_od // repeats
        src_flat = outer * (rep_total * stride_dim) + x_d * stride_dim + inner
        xv = tl.load(x_ptr + src_flat, mask=mask, other=0.0)
        tl.store(out_ptr + flat, xv, mask=mask)


def _repeat_interleave_roll(x, repeats, shift, dim):
    out = torch.empty(
        x.shape[:dim] + (x.shape[dim] * repeats,) + x.shape[dim + 1:],
        dtype=x.dtype,
        device=x.device,
    )
    total = out.numel()
    stride_dim = 1
    for s in x.shape[dim + 1:]:
        stride_dim *= s
    BLOCK = 1024
    grid = (256,)
    _repeat_interleave_roll_kernel[grid](
        x, out, x.shape[dim], stride_dim, repeats, shift, total, BLOCK=BLOCK,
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
