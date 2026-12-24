import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(
    x_ptr,
    out_ptr,
    dim,
    total,
    shift,
    BLOCK: tl.constexpr,
):
    # General N-D roll along a single dimension `dim` by `shift`.
    # out[idx] = x[(idx - shift) mod size(dim)].
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        flat = start + tl.arange(0, BLOCK)
        mask = flat < total
        # Recover the index along `dim` from the flat index.
        # We are given the dim size via the shape; reconstruct by division.
        # Compute idx_dim and the "outer" stride-based position.
        # out_dim_index = (idx_dim - shift) mod dim
        # We need idx_dim = (flat // stride_dim) % dim, where stride_dim is the
        # product of sizes of dims after `dim`. We pass it implicitly by
        # computing the flat index in a dim-major way: treat the tensor as
        # (outer, dim, inner).
        # inner = flat % stride_dim ; mid = (flat // stride_dim) % dim ;
        # outer = flat // (dim * stride_dim)
        # src_flat = outer*(dim*stride_dim) + ((mid - shift) mod dim)*stride_dim + inner
        # stride_dim is computed from the shape in the host and passed here.
        pass


@triton.jit
def _roll_kernel2(
    x_ptr,
    out_ptr,
    dim_size,
    stride_dim,
    shift,
    total,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        flat = start + tl.arange(0, BLOCK)
        mask = flat < total
        inner = flat % stride_dim
        mid = (flat // stride_dim) % dim_size
        outer = flat // (dim_size * stride_dim)
        src_mid = (mid - shift) % dim_size
        src_flat = outer * (dim_size * stride_dim) + src_mid * stride_dim + inner
        xv = tl.load(x_ptr + src_flat, mask=mask, other=0.0)
        tl.store(out_ptr + flat, xv, mask=mask)


def _roll(x, shift, dim):
    out = torch.empty_like(x)
    total = x.numel()
    stride_dim = 1
    for s in x.shape[dim + 1:]:
        stride_dim *= s
    BLOCK = 1024
    grid = (256,)
    _roll_kernel2[grid](
        x, out, x.shape[dim], stride_dim, shift, total, BLOCK=BLOCK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, repeats, shifts, dimensions):
        super(ModelNew, self).__init__()
        self.repeats = int(repeats)
        self.shifts = int(shifts)
        self.dimensions = int(dimensions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.repeat_interleave(x, self.repeats, self.dimensions)
        return _roll(x, self.shifts, self.dimensions)
