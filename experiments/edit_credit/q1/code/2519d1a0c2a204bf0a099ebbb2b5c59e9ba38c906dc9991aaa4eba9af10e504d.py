import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sinc_prelu_1d(X, W, Y, M, N, total_elems,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_elems

    # Compute row and col indices
    row_idx = offs // N
    col_idx = offs % N

    x = tl.load(X + offs, mask=mask, other=0.0)

    pi_x = 3.14159265358979323846 * x
    sinc_x = tl.where(pi_x == 0, 1.0, tl.sin(pi_x) / pi_x)

    w = tl.load(W + col_idx, mask=mask, other=0.0)

    result = tl.where(sinc_x > 0, sinc_x, w * sinc_x)

    tl.store(Y + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        total_elems = M * N
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_elems, BLOCK_SIZE),)
        _sinc_prelu_1d[grid](x, self.prelu.weight, y, M, N, total_elems,
                             BLOCK_SIZE=BLOCK_SIZE)
        return y
