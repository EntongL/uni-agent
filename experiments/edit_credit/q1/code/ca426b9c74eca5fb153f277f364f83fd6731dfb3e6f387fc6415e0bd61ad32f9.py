import torch
import triton
import triton.language as tl


# Reference operator:
#   Model(dim).forward(x, y) = torch.ceil(torch.stack([x, y], dim=dim))
#
# x, y are contiguous 4-D tensors of shape [S0, S1, S2, S3].
# torch.stack inserts a new axis of size 2 at position `dim` (0..3), giving a
# rank-5 output. For stack-index b in {0,1}, the sub-slice out[..., b, ...]
# equals ceil(x) when b == 0 and ceil(y) when b == 1, laid out in the
# output's contiguous memory. We compute each output element by decomposing its
# flat offset into the 5-D output index, reading the stacked axis value b to
# pick the source tensor, then gathering the corresponding source element and
# applying ceil.


@triton.jit
def _stack_ceil_4d_kernel(
    out_ptr,          # *out, contiguous rank-5 [oS0,oS1,oS2,oS3,oS4]
    x_ptr,            # *f32, contiguous [S0,S1,S2,S3]
    y_ptr,            # *f32, contiguous [S0,S1,S2,S3]
    S0, S1, S2, S3,   # source extents (ints)
    oS0, oS1, oS2, oS3, oS4,  # output extents (ints)
    total,            # total output elements
    STACK_DIM: tl.constexpr,  # position of the inserted axis in {0,1,2,3}
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # Decompose flat offset `offs` into the 5 output indices (row-major).
    # idx_k for k in 0..4 with oS4 innermost.
    r4 = offs % oS4
    t4 = offs // oS4
    r3 = t4 % oS3
    t3 = t4 // oS3
    r2 = t3 % oS2
    t2 = t3 // oS2
    r1 = t2 % oS1
    t1 = t2 // oS1
    r0 = t1 % oS0

    # Map output indices to the ordered source index list [j0,j1,j2,j3] where
    # position STACK_DIM is dropped (that is the stacked axis b). Also produce
    # b (the stacked-axis value, 0 or 1).
    # Build a 5-tuple (r0,r1,r2,r3,r4) and select via STACK_DIM.
    if STACK_DIM == 0:
        b = r0
        j0 = r1
        j1 = r2
        j2 = r3
        j3 = r4
    elif STACK_DIM == 1:
        b = r1
        j0 = r0
        j1 = r2
        j2 = r3
        j3 = r4
    elif STACK_DIM == 2:
        b = r2
        j0 = r0
        j1 = r1
        j2 = r3
        j3 = r4
    else:  # STACK_DIM == 3
        b = r3
        j0 = r0
        j1 = r1
        j2 = r2
        j3 = r4

    # Contiguous source flat index for [j0,j1,j2,j3].
    src_flat = ((j0 * S1 + j1) * S2 + j2) * S3 + j3

    x_off = tl.where(b == 0, src_flat, 0)
    y_off = tl.where(b == 1, src_flat, 0)

    # Gather from the selected source. Both loads are masked by `mask`; the
    # unselected branch reads index 0 (safe, in-bounds for non-empty tensors).
    xb = tl.load(x_ptr + x_off, mask=mask & (b == 0))
    yb = tl.load(y_ptr + y_off, mask=mask & (b == 1))
    val = tl.where(b == 0, xb, yb)
    val = tl.ceil(val)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x, y):
        dim = int(self.dim)
        xs = list(x.shape)
        rank = x.dim()
        dev = x.device
        dt = x.dtype

        # Output shape: insert a size-2 axis at position `dim`.
        oshape = list(xs)
        oshape.insert(dim, 2)
        out = torch.empty(oshape, device=dev, dtype=dt)

        # Source extents (assume contiguous 4-D as in reference; general rank
        # handled by treating the flat layout generically below).
        total = out.numel()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        # Reference tensors are contiguous 4-D [S0,S1,S2,S3]. Extend to rank 4.
        S0, S1, S2, S3 = xs[0], xs[1], xs[2], xs[3]
        oS0, oS1, oS2, oS3, oS4 = oshape[0], oshape[1], oshape[2], oshape[3], oshape[4]

        _stack_ceil_4d_kernel[grid](
            out, x, y,
            S0, S1, S2, S3,
            oS0, oS1, oS2, oS3, oS4,
            total,
            STACK_DIM=dim,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
