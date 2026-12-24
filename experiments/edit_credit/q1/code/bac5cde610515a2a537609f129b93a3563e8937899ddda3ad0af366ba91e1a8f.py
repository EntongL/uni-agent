import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr):
    # x: (N, M) row-major. Compute cumsum along dim=1 then mish.
    row = tl.program_id(0)
    base = x_ptr + row * M
    out_base = out_ptr + row * M
    for start in range(0, M, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < M
        vals = tl.load(base + cols, mask=mask, other=0.0)
        # exclusive prefix within the block
        block_excl = tl.cumsum(vals, axis=0) - vals
        # running sum from previous blocks: sum of all previous elements
        # compute via a full row prefix: we need the sum of elements before `start`
        # Do a second pass over previous elements.
        prev_sum = tl.zeros((), dtype=vals.dtype)
        for s2 in range(0, start, BLOCK_N):
            c2 = s2 + tl.arange(0, BLOCK_N)
            m2 = c2 < M
            v2 = tl.load(base + c2, mask=m2, other=0.0)
            prev_sum += tl.sum(v2, axis=0)
        inclusive = prev_sum + block_excl + vals
        # mish: x * tanh(softplus(x)) = x * tanh(ln(1+exp(x)))
        y = inclusive * tl.math.tanh(tl.math.log1p(tl.exp(inclusive)))
        tl.store(out_base + cols, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()
        # flatten to 2D: (N, M) where M is the last dim (dim=1 in 4D means
        # second-to-last). Reference uses dim=1 on a 4D tensor (16,3,512,512).
        # dim=1 => the 3 axis. To be safe, treat the tensor as (..., 3, 512, 512)
        # and cumsum along axis=1. We reshape to 2D grouping the first dim(s)
        # into rows and keep the axis-1 size * axis-2 size? No: cumsum is only
        # along axis 1, so rows must be split such that each row spans one
        # contiguous axis-1 segment. Reshape to (d0 * d1, d2 * d3)? That would
        # merge axis1 into rows. Instead reshape so axis1 is the column dim.
        # Simplest: permute so the cumsum axis becomes the last dim, do 2D cumsum.
        d0, d1, d2, d3 = shape
        # Move axis 1 to the end: (d0, d2, d3, d1)
        xp = x.permute(0, 2, 3, 1).contiguous()
        N = d0 * d2 * d3
        M = d1
        xp2 = xp.reshape(N, M)
        out = torch.empty_like(xp2)
        BLOCK_N = 256
        grid = (N,)
        _cumsum_mish_kernel[grid](xp2, out, N, M, BLOCK_N=BLOCK_N)
        result = out.reshape(d0, d2, d3, d1).permute(0, 3, 1, 2).contiguous()
        return result
