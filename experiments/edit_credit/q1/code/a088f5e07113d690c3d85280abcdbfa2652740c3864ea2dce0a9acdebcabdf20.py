import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_logical_and_kernel(x_ptr, y_ptr, out_ptr, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + row * N + offs, mask=mask, other=0.0)
    dot = tl.sum(x * y)
    norm_x = tl.sqrt(tl.sum(x * x))
    norm_y = tl.sqrt(tl.sum(y * y))
    denom = norm_x * norm_y + eps
    cos = dot / denom
    result = (cos > 0.5) & (cos < 0.8)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, reduction_dim):
        super(ModelNew, self).__init__()
        self.embedding_dim = embedding_dim
        self.reduction_dim = reduction_dim

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        rows = x.shape[0]
        N = x.shape[1]
        out = torch.empty(rows, dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _cosine_logical_and_kernel[(rows,)](x, y, out, N, 1e-8, BLOCK_N=BLOCK_N)
        return out
