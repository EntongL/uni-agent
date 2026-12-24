import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_dim1_kernel(x_ptr, out_ptr, size_2,
                               BLOCK: tl.constexpr):
    # x is [1, size_2]; row index 0
    offs = tl.arange(0, BLOCK)
    mask = offs < size_2
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    # softmax along dim 1
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    exp_x = tl.where(mask, exp_x, 0.0)
    softmax_x = exp_x / tl.sum(exp_x, axis=0)
    # topk k=2: find max, then max of remaining
    max1 = tl.max(softmax_x, axis=0)
    # zero out the first max occurrence
    # find argmax
    argmax1 = tl.argmax(softmax_x, axis=0)
    remaining = tl.where(offs == argmax1, float('-inf'), softmax_x)
    max2 = tl.max(remaining, axis=0)
    # output is [1, 2]: out[0,0] = max1, out[0,1] = max2
    out_offs = tl.arange(0, 2)
    # store max1 at out[0], max2 at out[1]
    tl.store(out_ptr + 0, max1)
    tl.store(out_ptr + 1, max2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        size_2 = x.shape[1]
        out = torch.empty((1, 2), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(size_2)
        _softmax_topk_dim1_kernel[(1,)](x, out, size_2, BLOCK=BLOCK)
        return out
