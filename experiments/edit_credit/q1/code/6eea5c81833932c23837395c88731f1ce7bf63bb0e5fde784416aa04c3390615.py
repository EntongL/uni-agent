import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(x_ptr, out_ptr,
                      n0, n1, n2,
                      shift, dim,
                      total,
                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # decompose flat index into (i0, i1, i2)
    i0 = offs // (n1 * n2)
    i1 = (offs // n2) % n1
    i2 = offs % n2
    # roll: out[i] = x[(i - shift) mod n]; add n to keep modulo non-negative
    if dim == 0:
        src0 = (i0 - shift + n0) % n0
        src1 = i1
        src2 = i2
    elif dim == 1:
        src0 = i0
        src1 = (i1 - shift + n1) % n1
        src2 = i2
    else:
        src0 = i0
        src1 = i1
        src2 = (i2 - shift + n2) % n2
    src_off = src0 * (n1 * n2) + src1 * n2 + src2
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
        n0, n1, n2 = x.shape[0], x.shape[1], x.shape[2]
        total = n0 * n1 * n2
        out = torch.empty_like(x)
        BLOCK = 128
        grid = (256,)
        _roll_pow_kernel[grid](
            x, out,
            n0, n1, n2,
            self.shift, self.dim,
            total,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
