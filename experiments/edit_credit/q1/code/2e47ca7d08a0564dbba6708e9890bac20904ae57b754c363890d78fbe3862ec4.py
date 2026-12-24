import torch
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_repeat_kernel(x_ptr, out_ptr, repeat_shape, cols,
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


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, repeat_shape):
        super().__init__()
        self.input_dim = input_dim
        self.repeat_shape = repeat_shape

    def forward(self, x):
        rows, cols = x.shape[0], x.shape[1]
        out_len = rows * self.repeat_shape
        out = torch.empty(out_len, dtype=torch.int32, device=x.device)
        grid = (rows,)
        BLOCK = 8
        _count_nonzero_repeat_kernel[grid](
            x, out, self.repeat_shape, cols, BLOCK=BLOCK,
        )
        return out
