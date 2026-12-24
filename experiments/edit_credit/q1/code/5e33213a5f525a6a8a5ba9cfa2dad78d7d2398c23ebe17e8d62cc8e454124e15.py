import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk2_kernel(x_ptr, out_ptr, N,
                          dim_size,
                          dim_stride, row_stride,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < dim_size

    xp = x_ptr + row * row_stride + offs * dim_stride
    x = tl.load(xp, mask=mask, other=float("-inf")).to(tl.float32)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    p = e / tl.sum(e, axis=0)

    # top-2 of p over the dim axis (largest first), via argmax + masked exclusion
    i1 = tl.argmax(p, axis=0)
    mx1 = tl.max(tl.where(offs == i1, p, float("-inf")), axis=0)
    p2 = tl.where(offs == i1, float("-inf"), p)
    i2 = tl.argmax(p2, axis=0)
    mx2 = tl.max(tl.where(offs == i2, p2, float("-inf")), axis=0)

    op = out_ptr + row * 2 * row_stride
    tl.store(op + 0 * row_stride, mx1)
    tl.store(op + 1 * row_stride, mx2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        dim = self.dim
        dim_size = x.size(dim)

        # flat contiguous element count per row (grid row -> x[row*row_stride])
        row_stride = 1
        for i in range(nd):
            if i != dim:
                row_stride *= x.size(i)
        dim_stride = x.stride(dim)

        oshape = list(x.shape)
        oshape[dim] = 2
        out = torch.empty(oshape, dtype=x.dtype, device=x.device)

        numel = x.numel()
        N = int(numel // dim_size)

        if N > 0:
            BLOCK_N = triton.next_power_of_2(dim_size)
            _softmax_topk2_kernel[(N,)](
                x, out, N,
                dim_size,
                dim_stride, row_stride,
                BLOCK_N=BLOCK_N,
            )
        return out
