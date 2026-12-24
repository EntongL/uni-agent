import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr,
    y_ptr,
    N,            # total number of elements
    dim1,
    dim2,
    size1,        # size of dim1
    size2,        # size of dim2
    s1,           # stride of dim1
    s2,           # stride of dim2
    s1s2,         # s1 * s2
    s12,          # s1 + s2
    s01,          # s0 * size1
    s012,         # s0 * size1 * size2
    s123,         # s1 + s2 + s3
    s0123,        # s0 * size1 * size2 * size3
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for start in range(pid, N, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N

        # unravel linear offset into (i0, i1, i2, i3)
        r = offs
        i3 = r % size2
        r = r // size2
        i2 = r % size2
        r = r // size2
        i1 = r % size1
        i0 = r // size1

        # flip dims 1 and 2
        j1 = size1 - 1 - i1
        j2 = size2 - 1 - i2

        # source offset in x
        src_off = i0 * s0123 + j1 * s1 + j2 * s2 + i3 * s123

        val = tl.load(x_ptr + src_off, mask=mask, other=0.0)

        # triu: keep only where row index (dim2) <= col index (dim3)
        keep = i2 <= i3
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
        y = torch.empty_like(x)
        N = x.numel()

        # build strides
        strides = list(x.stride())
        s1 = strides[dim1]
        s2 = strides[dim2]
        size1 = shape[dim1]
        size2 = shape[dim2]
        s1s2 = s1 * s2
        s12 = s1 + s2
        s01 = strides[0] * size1
        s012 = strides[0] * s1s2
        s123 = s1 + s2 + strides[3]
        s0123 = strides[0] * s1s2 * shape[3]

        BLOCK = 1024
        grid = (256,)
        _flip_triu_kernel[grid](
            x, y,
            N,
            dim1, dim2,
            size1, size2,
            s1, s2,
            s1s2, s12, s01, s012, s123, s0123,
            BLOCK=BLOCK,
        )
        return y
