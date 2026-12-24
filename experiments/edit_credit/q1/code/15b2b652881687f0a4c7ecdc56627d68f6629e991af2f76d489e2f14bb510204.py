import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(
    x_ptr,
    out_ptr,
    dim_size,
    shift,
    outer,
    inner,
    BLOCK: tl.constexpr,
):
    # x and out are contiguous. Only axis `dim` is rolled.
    # For a flat index f: outer = f // (dim_size*inner), k = (f // inner) % dim_size, r = f % inner
    # out[f] = x[outer*dim_size*inner + ((k - shift) mod dim_size)*inner + r] ** 2
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = outer * dim_size * inner
    mask = offs < total

    di = offs // inner
    r = offs % inner
    k = di % dim_size
    outer_i = di // dim_size

    src_k = (k - shift) % dim_size
    src = (outer_i * dim_size + src_k) * inner + r

    val = tl.load(x_ptr + src, mask=mask)
    tl.store(out_ptr + offs, val * val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift, dim):
        super(ModelNew, self).__init__()
        self.shift = shift
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        dim_size = shape[self.dim]
        inner = 1
        for d in range(self.dim + 1, len(shape)):
            inner *= shape[d]
        outer = 1
        for d in range(0, self.dim):
            outer *= shape[d]
        shift = self.shift % dim_size if dim_size > 0 else 0
        BLOCK = 128
        grid = (256,)
        _roll_pow_kernel[grid](
            x,
            out,
            dim_size,
            shift,
            outer,
            inner,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
