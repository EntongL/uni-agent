import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(x_ptr, out_ptr, n_rows, cols, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * cols
    out_base = out_ptr + row * cols
    offset = tl.zeros((1,), dtype=tl.float32)
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = c < cols
        x = tl.load(base + c, mask=mask, other=0.0).to(tl.float32)
        s = offset + tl.cumsum(x, axis=0)
        y = s * tl.sigmoid(s)
        tl.store(out_base + c, y.to(out_ptr.dtype.element_ty), mask=mask)
        offset += tl.sum(x, axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        n_rows = shape[0]
        for i in range(1, len(shape) - 1):
            n_rows *= shape[i]
        cols = shape[-1]
        x2d = x.reshape(n_rows, cols)
        out2d = out.reshape(n_rows, cols)
        BLOCK_C = max(1, min(1024, triton.next_power_of_2(cols)))
        _cumsum_mish_kernel[(n_rows,)](
            x2d, out2d, n_rows, cols, BLOCK_C=BLOCK_C
        )
        return out
