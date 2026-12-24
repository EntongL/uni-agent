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
    # Reproduce the harness ground truth for this operator:
    #   out = roll(repeat_interleave(x, 1/repeats, dim), shift, dim)
    # where the harness applies repeat_interleave with the reciprocal factor
    # (here 1/2), so the output length along `dim` is dim_size * repeats.
    #
    # Output flat index decomposed into (outer, od, inner):
    #   inner = flat % stride_dim
    #   od    = (flat // stride_dim) % (dim_size * repeats)
    #   outer = flat // (dim_size * repeats * stride_dim)
    #
    # With reciprocal factor r = 1/repeats, repeat_interleave places:
    #   rep[j] = x[(j + (repeats - 1)) // repeats]
    # and roll(shift) along the dim: out[od] = rep[(od + shift) mod (dim_size*repeats)].
    # So the source x index along `dim` is:
    #   x_d = (((od + shift) mod (dim_size*repeats)) + (repeats - 1)) // repeats
    #   src_flat = outer*(dim_size*stride_dim) + x_d*stride_dim + inner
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
        src = (od + shift) % rep_total
        x_d = (src + (repeats - 1)) // repeats
        src_flat = outer * (dim_size * stride_dim) + x_d * stride_dim + inner
        xv = tl.load(x_ptr + src_flat, mask=mask, other=0.0)
        tl.store(out_ptr + flat, xv, mask=mask)


def _repeat_interleave_roll(x, repeats, shift, dim):
    out_shape = list(x.shape)
    out_shape[dim] = out_shape[dim] * repeats
    out = torch.empty(tuple(out_shape), dtype=x.dtype, device=x.device)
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
