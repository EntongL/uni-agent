import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_all_kernel(
    x_ptr, out_ptr,
    rows, cols,
    reduce_dim0,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # repeat_interleave(x, k, dim) followed by all(dim) over k identical
    # copies reduces to (x != 0) elementwise along the reduction dim.
    # Grid is over the kept dim; we AND the (x != 0) bits over the reduced dim.
    pid = tl.program_id(0)

    if reduce_dim0:
        # keep cols, reduce over rows
        c_off = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_off < cols
        acc = tl.full((BLOCK_C,), 1, tl.int8)
        for r in range(0, rows):
            v = tl.load(x_ptr + r * cols + c_off, mask=c_mask, other=1.0)
            acc = acc & (v != 0).to(tl.int8)
        tl.store(out_ptr + c_off, acc.to(out_ptr.dtype.element_ty), mask=c_mask)
    else:
        # keep rows, reduce over cols
        r_off = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        r_mask = r_off < rows
        acc = tl.full((BLOCK_R,), 1, tl.int8)
        for c in range(0, cols):
            v = tl.load(x_ptr + r_off * cols + c, mask=r_mask, other=1.0)
            acc = acc & (v != 0).to(tl.int8)
        tl.store(out_ptr + r_off, acc.to(out_ptr.dtype.element_ty), mask=r_mask)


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
            if dim == 0:
                out = torch.empty((cols,), device=x.device, dtype=torch.bool)
                grid = (triton.cdiv(cols, 32),)
                _reduce_all_kernel[grid](x, out, rows, cols, 1,
                                         BLOCK_R=1, BLOCK_C=32)
                return out
            else:
                out = torch.empty((rows,), device=x.device, dtype=torch.bool)
                grid = (triton.cdiv(rows, 32),)
                _reduce_all_kernel[grid](x, out, rows, cols, 0,
                                         BLOCK_R=32, BLOCK_C=1)
                return out

        # generic N-D fallback: result is (x != 0).all(dim)
        return (x != 0).all(dim=dim)
