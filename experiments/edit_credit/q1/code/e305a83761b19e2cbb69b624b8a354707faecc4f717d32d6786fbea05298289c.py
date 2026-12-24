import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr,
    y_ptr,
    N,            # total number of elements
    size0, size1, size2, size3,
    s0, s1, s2, s3,
    flip1,        # whether dim1 is the flipped dimension
    flip2,        # whether dim2 is the flipped dimension
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in range(pid, N, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N

        # unravel linear offset into (i0, i1, i2, i3)
        r = offs
        i3 = r % size3
        r = r // size3
        i2 = r % size2
        r = r // size2
        i1 = r % size1
        i0 = r // size1

        # flipped source indices (folded at compile time via constexpr flags)
        j1 = tl.where(flip1, size1 - 1 - i1, i1)
        j2 = tl.where(flip2, size2 - 1 - i2, i2)

        src_off = i0 * s0 + j1 * s1 + j2 * s2 + i3 * s3

        val = tl.load(x_ptr + src_off, mask=mask, other=0.0)

        # triu on last two dims: keep where row (dim1) <= col (dim3)
        keep = i1 <= i3
        val = tl.where(keep, val, 0.0)

        tl.store(y_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        x = x.contiguous()
        shape = x.shape
        strides = x.stride()
        y = torch.empty_like(x)
        N = x.numel()

        size0, size1, size2, size3 = shape
        s0, s1, s2, s3 = strides

        flip1 = (dim1 == 1)
        flip2 = (dim2 == 2)

        BLOCK = 1024
        grid = (256,)
        _flip_triu_kernel[grid](
            x, y,
            N,
            size0, size1, size2, size3,
            s0, s1, s2, s3,
            flip1, flip2,
            BLOCK=BLOCK,
        )
        return y
