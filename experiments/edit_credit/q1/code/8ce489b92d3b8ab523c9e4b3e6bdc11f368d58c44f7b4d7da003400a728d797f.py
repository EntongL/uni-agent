import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    # load full row
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom
    result = (softmax > 0.5).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * n_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_rows, n_cols = x.shape
        BLOCK = triton.next_power_of_2(n_cols)
        _softmax_gt_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
