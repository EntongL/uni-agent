import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(X, Out, N, dim_size: tl.constexpr):
    # X shape: (N, dim_size), operate along last dim (dim_size elements)
    row = tl.program_id(0)
    cols = tl.arange(0, dim_size)
    x = tl.load(X + row * dim_size + cols)
    # softmax along the dim
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    softmax = exp / tl.sum(exp, axis=0)
    # topk k=2: find max, then max of remaining
    m1 = tl.max(softmax, axis=0)
    # zero out the first max occurrence, find second max
    # use argmax to identify index of max
    idx_max = tl.argmax(softmax, axis=0)
    masked = tl.where(cols == idx_max, -float('inf'), softmax)
    m2 = tl.max(masked, axis=0)
    # result: top2 values sorted descending: [m1, m2]
    # Out shape: (N, 2)
    tl.store(Out + row * 2 + 0, m1)
    tl.store(Out + row * 2 + 1, m2)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        # x shape: (1, 5), dim=1 -> operate along last dim
        dim_size = x.shape[self.dim]
        n_rows = x.numel() // dim_size
        out = torch.empty((n_rows, 2), device=x.device, dtype=x.dtype)
        _softmax_topk_kernel[(n_rows,)](x, out, n_rows, dim_size=dim_size)
        # reference returns topk result with shape (1, 2) for input (1,5)
        return out.reshape(x.shape[0], 2)
