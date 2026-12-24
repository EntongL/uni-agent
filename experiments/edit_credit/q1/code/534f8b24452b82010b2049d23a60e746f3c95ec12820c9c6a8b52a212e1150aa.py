import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_clamp_kernel(x_ptr, out_ptr, rows, row_stride, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < rows
    ptrs = x_ptr + col * row_stride + offs
    x = tl.load(ptrs, mask=mask, other=0.0)
    # manual inclusive prefix sum (tl.cumsum unsupported on this backend):
    # out[i] = sum_{j<=i} x[j]
    lower = tl.arange(0, BLOCK)[:, None] <= tl.arange(0, BLOCK)[None, :]
    c = tl.sum(tl.where(lower, x[None, :], 0.0), axis=1)
    c = tl.minimum(tl.maximum(c, 0.0), 1.0)
    tl.store(out_ptr + col * row_stride + offs, c, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        row_stride = x.stride(0)
        BLOCK = triton.next_power_of_2(rows)
        grid = (x.shape[1],)
        _cumsum_clamp_kernel[grid](x, out, rows, row_stride, BLOCK=BLOCK)
        return out
