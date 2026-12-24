import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softmax_kernel(x_ptr, weight_ptr, out_ptr, num_cols, dim, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if dim == 1:
        # softmax along columns (axis 1)
        cols = tl.arange(0, BLOCK)
        mask = cols < num_cols
        x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('-inf'))
        w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
        # PReLU: x * w where x > 0 else w * x  (PReLU: max(0,x) + w*min(0,x))
        y = tl.where(x > 0, x, w * x)
        # softmax along columns
        y_max = tl.max(y, axis=0)
        exp = tl.exp(y - y_max)
        out = exp / tl.sum(exp, axis=0)
        tl.store(out_ptr + row * num_cols + cols, out, mask=mask)
    else:
        # softmax along rows (axis 0); each program handles one column
        col = row
        rows = tl.arange(0, BLOCK)
        mask = rows < num_cols
        x = tl.load(x_ptr + rows * num_cols + col, mask=mask, other=float('-inf'))
        w = tl.load(weight_ptr + col)
        y = tl.where(x > 0, x, w * x)
        y_max = tl.max(y, axis=0)
        exp = tl.exp(y - y_max)
        out = exp / tl.sum(exp, axis=0)
        tl.store(out_ptr + rows * num_cols + col, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, num_parameters, dim):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=0.25)
        self.softmax = dim

    def forward(self, x):
        out = torch.empty_like(x)
        num_rows, num_cols = x.shape
        BLOCK = triton.next_power_of_2(max(num_rows, num_cols))
        if self.softmax == 1:
            grid = (num_rows,)
        else:
            grid = (num_cols,)
        _prelu_softmax_kernel[grid](
            x, self.prelu.weight, out, num_cols, self.softmax, BLOCK=BLOCK,
        )
        return out
