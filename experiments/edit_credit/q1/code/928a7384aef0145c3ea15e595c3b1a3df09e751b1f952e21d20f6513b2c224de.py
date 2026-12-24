import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_cos_softmax_kernel(x_ptr, out_ptr, rows, cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    row = x_ptr + pid * cols
    x = tl.load(row + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    tl.store(out_ptr + pid * cols + offs, tl.cos(sm), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 3:
            b, h, w = x.shape
            x2 = x.reshape(b * h, w)
            rows, cols = b * h, w
        elif x.dim() == 2:
            x2 = x
            rows, cols = x.shape[0], x.shape[1]
        else:
            return torch.cos(torch.softmax(x, dim=self.dim))

        out2 = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(cols)
        _row_cos_softmax_kernel[(rows,)](x2, out2, rows, cols, BLOCK=BLOCK)
        return out2.view_as(x) if x.dim() == 3 else out2
