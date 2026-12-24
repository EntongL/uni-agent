import torch
import triton
import triton.language as tl


@triton.jit
def _arange_multiply_kernel(x_ptr, out_ptr, start, end,
                            x0, x1, x2, x3,
                            BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # output shape: [x0, end-start, x2, x3]
    o1 = end - start
    total = x0 * o1 * x2 * x3
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    # output coordinates (row-major) over [x0, o1, x2, x3]
    d23 = x2 * x3
    i1 = (idx // d23) % o1
    # x coordinate along dim1 is 0 (x has size 1 there)
    x_idx = (idx // d23) // o1 * (x1 * d23) + (idx % d23)
    arange_val = (start + i1).to(x_ptr.dtype.element_ty)
    x = tl.load(x_ptr + x_idx, mask=mask, other=0.0)
    result = x * arange_val
    tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, start, end, multiplier):
        super().__init__()
        self.start = start
        self.end = end
        self.multiplier = multiplier

    def forward(self, x):
        shape = x.shape
        x0, x1, x2, x3 = shape[0], shape[1], shape[2], shape[3]
        o1 = self.end - self.start
        out = torch.empty((x0, o1, x2, x3), device=x.device, dtype=x.dtype)
        total = x0 * o1 * x2 * x3
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _arange_multiply_kernel[grid](
            x, out, self.start, self.end,
            x0, x1, x2, x3,
            BLOCK=BLOCK,
        )
        return out
