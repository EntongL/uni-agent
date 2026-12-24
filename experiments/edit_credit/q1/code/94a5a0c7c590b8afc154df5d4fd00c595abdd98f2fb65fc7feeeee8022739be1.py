import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gt_kernel(x_ptr, out_ptr, num_cols, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    p = e / tl.sum(e, axis=0)
    result = (p > 0.5).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        num_rows = x.shape[0]
        num_cols = x.shape[1]
        BLOCK_N = triton.next_power_of_2(num_cols)
        grid = (num_rows,)
        _softmax_gt_kernel[grid](x, out, num_cols, BLOCK_N=BLOCK_N)
        return out
