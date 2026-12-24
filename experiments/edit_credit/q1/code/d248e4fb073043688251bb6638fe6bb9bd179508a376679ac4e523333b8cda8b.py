import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_repeat_kernel(x_ptr, out_ptr, input_dim, repeat_shape,
                                  rows, cols, BLOCK: tl.constexpr):
    # x is 2D [rows, cols]. input_dim is the reduction dim.
    # count_nonzero along input_dim, then repeat_interleave by repeat_shape.
    if input_dim == 1:
        # reduce over cols for each row
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < cols
        vals = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)
        cnt = tl.sum((vals != 0).to(tl.int32))
        # repeat_interleave: output[row * repeat_shape + k] = cnt for k in [0, repeat_shape)
        koffs = tl.arange(0, BLOCK)
        kmask = koffs < repeat_shape
        tl.store(out_ptr + row * repeat_shape + koffs, cnt, mask=kmask)
    else:
        # input_dim == 0: reduce over rows for each col
        col = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < rows
        vals = tl.load(x_ptr + offs * cols + col, mask=mask, other=0.0)
        cnt = tl.sum((vals != 0).to(tl.int32))
        koffs = tl.arange(0, BLOCK)
        kmask = koffs < repeat_shape
        tl.store(out_ptr + col * repeat_shape + koffs, cnt, mask=kmask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, repeat_shape):
        super().__init__()
        self.input_dim = input_dim
        self.repeat_shape = repeat_shape

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 1:
            rows, cols = 1, x.shape[0]
        else:
            rows, cols = x.shape[0], x.shape[1]
        if self.input_dim == 1:
            out_len = rows * self.repeat_shape
        else:
            out_len = cols * self.repeat_shape
        out = torch.empty(out_len, dtype=torch.int32, device=x.device)
        if self.input_dim == 1:
            grid = (rows,)
        else:
            grid = (cols,)
        BLOCK = max(rows, cols, self.repeat_shape)
        _count_nonzero_repeat_kernel[grid](
            x, out, self.input_dim, self.repeat_shape,
            rows, cols, BLOCK=BLOCK,
        )
        return out
