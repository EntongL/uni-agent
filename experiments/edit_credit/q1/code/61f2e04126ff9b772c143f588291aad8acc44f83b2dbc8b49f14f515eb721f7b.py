import torch
import triton
import triton.language as tl


@triton.jit
def _stack2_kernel(
    src1_ptr,
    src2_ptr,
    dst_ptr,
    n1: tl.constexpr,
    n2: tl.constexpr,
    dim0: tl.constexpr,
    dim1: tl.constexpr,
    dim2: tl.constexpr,
    dim3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over tiles with tl.num_programs(0).
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    # Output shape: [2, dim0, dim1, dim2, dim3]
    out_per_src = dim0 * dim1 * dim2 * dim3
    total = 2 * out_per_src

    for offset in range(pid * BLOCK, total, num * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < total
        # Determine which source and which element
        src_idx = offs // out_per_src  # 0 or 1
        local = offs % out_per_src  # element within one source tensor

        # Decompose local into (d0, d1, d2, d3) row-major
        r3 = local % dim3
        t2 = local // dim3
        r2 = t2 % dim2
        t1 = t2 // dim2
        r1 = t1 % dim1
        r0 = t1 // dim1

        flat = r0 * (dim1 * dim2 * dim3) + r1 * (dim2 * dim3) + r2 * dim3 + r3

        v1 = tl.load(src1_ptr + flat, mask=mask & (src_idx == 0))
        v2 = tl.load(src2_ptr + flat, mask=mask & (src_idx == 1))
        val = tl.where(src_idx == 0, v1, v2)

        tl.store(dst_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        shape = x1.shape
        assert x2.shape == shape
        dim0, dim1, dim2, dim3 = shape
        out = torch.empty((2, dim0, dim1, dim2, dim3), dtype=x1.dtype, device=x1.device)

        out_per_src = dim0 * dim1 * dim2 * dim3
        total = 2 * out_per_src
        BLOCK = 1024
        grid = (256,)
        _stack2_kernel[grid](
            x1,
            x2,
            out,
            dim0,
            dim1,
            dim2,
            dim3,
            BLOCK=BLOCK,
        )
        return out
