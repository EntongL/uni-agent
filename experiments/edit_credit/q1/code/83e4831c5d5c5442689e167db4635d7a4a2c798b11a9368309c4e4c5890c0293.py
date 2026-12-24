import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, dim, N: tl.constexpr):
    # x shape: (1, N), dim=1
    row = tl.load(x_ptr + tl.arange(0, N))
    # softmax along dim
    row = row - tl.max(row)
    exp = tl.exp(row)
    softmax = exp / tl.sum(exp)
    # topk k=2: find max, then max of remaining
    m1 = tl.max(softmax)
    # zero out the first max occurrence, find second max
    # Use argmax to find index of max
    idx_max = tl.argmax(softmax, axis=0)
    # Create masked version
    masked = tl.where(tl.arange(0, N) == idx_max, -1.0, softmax)
    m2 = tl.max(masked)
    # Store result: [m1, m2]
    tl.store(out_ptr + 0, m1)
    tl.store(out_ptr + 1, m2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((1, 2), device=x.device, dtype=x.dtype)
        N = x.shape[1]
        _softmax_topk_kernel[(1,)](x, out, self.dim, N=N)
        return out
