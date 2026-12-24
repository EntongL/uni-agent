import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_repeat_dim1_kernel(x_ptr, out_ptr, repeat_shape, cols,
                                       BLOCK: tl.constexpr):
    # x is 2D [rows, cols]. Reduce over cols (dim=1) for each row.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    vals = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)
    cnt = tl.sum((vals != 0).to(tl.int32))
    koffs = tl.arange(0, BLOCK)
    kmask = koffs < repeat_shape
    tl.store(out_ptr + row * repeat_shape + koffs, cnt, mask=kmask)


@triton.jit
def _count_nonzero_repeat_dim0_kernel(x_ptr, out_ptr, repeat_shape, rows, cols,
                                       BLOCK: tl.constexpr):
    # x is 2D [rows, cols]. Reduce over rows (dim=0) for each col.
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < rows
    vals = tl.load(x_ptr + offs * cols + col, mask=mask, other=0.0)
    cnt = tl.sum((vals != 0).to(tl.int32))
    koffs = tl.arange(0, BLOCK)
    kmask = koffs < repeat_shape
    tl.store(out_ptr + col * repeat_shape + koffs, cnt, mask=kmask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, repeat_shape):
        super().__init__()
        self.input_dim = input_dim
        self.repeat_shape = repeat_shape

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 1:
            rows, cols = 1, x.shape[0]
        else:
            rows, cols = x.shape[0], x.shape[1]
        if self.input_dim == 1:
            out_len = rows * self.repeat_shape
            grid = (rows,)
            BLOCK = _next_pow2(cols if cols > self.repeat_shape else self.repeat_shape)
            out = torch.empty(out_len, dtype=torch.int32, device=x.device)
            _count_nonzero_repeat_dim1_kernel[grid](
                x, out, self.repeat_shape, cols, BLOCK=BLOCK,
            )
        else:
            out_len = cols * self.repeat_shape
            grid = (cols,)
            BLOCK = _next_pow2(rows if rows > self.repeat_shape else self.repeat_shape)
            out = torch.empty(out_len, dtype=torch.int32, device=x.device)
            _count_nonzero_repeat_dim0_kernel[grid](
                x, out, self.repeat_shape, rows, cols, BLOCK=BLOCK,
            )
        return out
