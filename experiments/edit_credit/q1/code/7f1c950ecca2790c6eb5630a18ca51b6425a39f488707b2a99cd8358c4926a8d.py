import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_lt_kernel(X, Y, threshold,
                   N: tl.constexpr,
                   BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=1.0)
    lt = x < threshold
    all_lt = tl.min(tl.where(mask, lt, True), 0)
    tl.store(Y + row, all_lt)


class ModelNew(nn.Module):
    def __init__(self, num_features, threshold):
        super().__init__()
        self.num_features = num_features
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        y = torch.empty((M, 1), dtype=torch.bool, device=x.device)
        # smallest power-of-2 block at least 16 and at least N
        block = 16
        while block < N:
            block = block * 2
        _all_lt_kernel[(M,)](x, y, self.threshold, N=N, BLOCK_N=block)
        return y
