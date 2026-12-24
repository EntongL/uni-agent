import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_all_kernel(
    x_ptr, out_ptr,
    rows, cols,
    BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # repeat_interleave(x, k, dim) followed by all(dim) over k identical
    # copies reduces to (x != 0) elementwise along the reduction dim.
    # Here we collapse the leading dim (rows) into the trailing dim (cols).
    pid_c = tl.program_id(0)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < cols

    acc = tl.full((BLOCK_C,), 1, tl.int8)
    for r in range(0, rows):
        v = tl.load(x_ptr + r * cols + c_off, mask=c_mask, other=1.0)
        acc = acc & (v != 0).to(tl.int8)

    tl.store(out_ptr + c_off, acc.to(out_ptr.dtype.element_ty), mask=c_mask)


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
                _reduce_all_kernel[grid](x, out, rows, cols,
                                         BLOCK_R=1, BLOCK_C=32)
                return out
            else:
                out = torch.empty((rows,), device=x.device, dtype=torch.bool)
                # transpose view: treat cols as the "rows" to reduce over
                xt = x.t().contiguous()
                grid = (triton.cdiv(rows, 32),)
                _reduce_all_kernel[grid](xt, out, cols, rows,
                                         BLOCK_R=1, BLOCK_C=32)
                return out

        # generic N-D: result is (x != 0).all(dim)
        return (x != 0).all(dim=dim)
