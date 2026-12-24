import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr,
                      size0, size1, size2,
                      shift, dim,
                      BLOCK: tl.constexpr):
    # Total elements
    total = size0 * size1 * size2
    pid = tl.program_id(0)
    # Each program handles BLOCK consecutive flattened indices
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # decompose flat index into (i0, i1, i2)
    i0 = offs // (size1 * size2)
    i1 = (offs // size2) % size1
    i2 = offs % size2
    # source index on dim
    if dim == 0:
        src0 = (i0 - shift) % size0
        src1 = i1
        src2 = i2
    elif dim == 1:
        src0 = i0
        src1 = (i1 - shift) % size1
        src2 = i2
    else:
        src0 = i0
        src1 = i1
        src2 = (i2 - shift) % size2
    src_off = src0 * (size1 * size2) + src1 * size2 + src2
    val = tl.load(x_ptr + src_off, mask=mask, other=0.0)
    res = val * val
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)
        size0 = shape[0]
        size1 = shape[1]
        size2 = shape[2]
        total = size0 * size1 * size2
        BLOCK = 128
        grid = (256,)
        _roll_pow_kernel[grid](
            x, out,
            size0, size1, size2,
            self.shift, self.dim,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
