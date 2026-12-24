import torch
import triton
import triton.language as tl


@triton.jit
def _roll_pow_kernel(
    x_ptr,
    out_ptr,
    total,
    dim_size,
    shift,
    outer,
    inner,
    BLOCK: tl.constexpr,
):
    # x and out are contiguous. Only axis `dim` is rolled.
    # flat index f -> outer_i = (f//inner)//dim_size, k = (f//inner)%dim_size, r = f%inner
    # out[f] = x[(outer_i*dim_size + ((k - shift) % dim_size))*inner + r] ** 2
    for base in range(tl.program_id(0) * BLOCK, total, tl.num_programs(0) * BLOCK):
        offs = base + tl.arange(0, BLOCK)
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
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        shape = x.shape
        dim_size = shape[self.dim]
        inner = 1
        for d in range(self.dim + 1, len(shape)):
            inner *= shape[d]
        outer = 1
        for d in range(0, self.dim):
            outer *= shape[d]
        shift = self.shift % dim_size if dim_size > 0 else 0
        total = x.numel()
        BLOCK = 128
        nblocks = (total + BLOCK - 1) // BLOCK
        grid = (nblocks,)
        _roll_pow_kernel[grid](
            x,
            out,
            total,
            dim_size,
            shift,
            outer,
            inner,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
