import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    base = X + pid * N
    out_base = Y + pid * N
    acc = tl.zeros([BLOCK_N], dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        cur = start + offs_n
        mask = cur < N
        x = tl.load(base + cur, mask=mask)
        x = tl.maximum(x, 0.0)
        acc += x
        tl.store(out_base + cur, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_N = max(triton.next_power_of_2(N), 16)
        _relu_cumsum_kernel[(M,)](x, y, M, N, BLOCK_N=BLOCK_N)
        return y
