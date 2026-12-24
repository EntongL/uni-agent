import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_kernel(
    x_ptr, out_ptr,
    rows, cols,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # repeat_interleave(x, k, dim) followed by all(dim) over k identical
    # copies reduces to (x != 0) elementwise along the reduction dim.
    #
    # out_ptr is a single flat buffer holding two results:
    #   out[0:cols]  = all over dim 0  -> shape (cols,)
    #   out[cols:cols+rows] = all over dim 1 -> shape (rows,)
    # Grid axis 0 covers both kept dims (rows + cols programs).
    pid = tl.program_id(0)

    if pid < cols:
        # reduce over rows, keep this column
        c = pid
        acc = tl.full((BLOCK_R,), 1, tl.int8)
        for r0 in range(0, rows, BLOCK_R):
            r_off = r0 + tl.arange(0, BLOCK_R)
            r_mask = r_off < rows
            v = tl.load(x_ptr + r_off * cols + c, mask=r_mask, other=1.0)
            acc = acc & (v != 0).to(tl.int8)
        tl.store(out_ptr + c, tl.min(acc).to(out_ptr.dtype.element_ty))
    else:
        # reduce over cols, keep this row
        r = pid - cols
        acc = tl.full((BLOCK_C,), 1, tl.int8)
        for c0 in range(0, cols, BLOCK_C):
            c_off = c0 + tl.arange(0, BLOCK_C)
            c_mask = c_off < cols
            v = tl.load(x_ptr + r * cols + c_off, mask=c_mask, other=1.0)
            acc = acc & (v != 0).to(tl.int8)
        tl.store(out_ptr + cols + r, tl.min(acc).to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.reduction_dim
        if dim < 0:
            dim += x.dim()

        if x.dim() == 2:
            rows, cols = x.shape
            buf = torch.empty((rows + cols,), device=x.device, dtype=torch.bool)
            grid = (rows + cols,)
            _repeat_all_kernel[grid](x, buf, rows, cols,
                                     BLOCK_R=32, BLOCK_C=32)
            if dim == 0:
                return buf[0:cols]
            return buf[cols:cols + rows]

        # generic N-D fallback: result is (x != 0).all(dim)
        return (x != 0).all(dim=dim)
