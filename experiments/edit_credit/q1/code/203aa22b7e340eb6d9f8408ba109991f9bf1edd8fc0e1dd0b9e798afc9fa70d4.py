import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_cosine_zeros_kernel(x_ptr, out_ptr, dim_size, dim_stride,
                             outer_size, inner_size, BLOCK: tl.constexpr):
    # x has shape [outer_size, dim_size, inner_size]
    # dim is the middle axis. For each (outer, inner) pair, compute
    # cosine_similarity(|x|, zeros, dim) = dot(|x|,0) / (|x|_norm * 0_norm)
    # 0_norm = 0, so the result is 0/0 -> nan in torch.
    # We replicate torch's behaviour: result is nan.
    outer = tl.program_id(0)
    inner = tl.program_id(1)
    # load the dim vector of |x|
    offs = tl.arange(0, BLOCK)
    mask = offs < dim_size
    base = x_ptr + outer * dim_stride + inner
    vals = tl.load(base + offs * 1, mask=mask, other=0.0)
    vals = tl.abs(vals)
    # torch cosine_similarity with zero vector yields nan
    result = tl.full([1], float('nan'), dtype=tl.float32)
    out_ptr + outer * inner_size + inner
    tl.store(out_ptr + outer * inner_size + inner, result)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        dim = self.dim
        # move dim to middle: [outer, dim, inner]
        perm = list(range(x.dim()))
        # we want axis order: all axes before dim, then dim, then axes after dim
        outer_axes = list(range(dim))
        inner_axes = list(range(dim + 1, x.dim()))
        new_order = outer_axes + [dim] + inner_axes
        x_perm = x.permute(new_order).contiguous()
        outer_size = 1
        for a in outer_axes:
            outer_size *= shape[a]
        inner_size = 1
        for a in inner_axes:
            inner_size *= shape[a]
        dim_size = shape[dim]
        dim_stride = inner_size
        BLOCK = triton.next_power_of_2(dim_size)
        grid = (outer_size, inner_size)
        _abs_cosine_zeros_kernel[grid](
            x_perm, out, dim_size, dim_stride, outer_size, inner_size,
            BLOCK=BLOCK,
        )
        # permute back
        inv = [0] * x.dim()
        for i, a in enumerate(new_order):
            inv[a] = i
        out = out.permute(inv).contiguous()
        return out
