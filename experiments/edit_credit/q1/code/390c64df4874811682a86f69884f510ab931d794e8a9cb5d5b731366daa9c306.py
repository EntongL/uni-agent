import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_row_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_SIZE)
    base = X + pid * N
    acc = tl.zeros([BLOCK_SIZE], dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        cur = start + offs_n
        cur_mask = cur < N
        x = tl.load(base + cur, mask=cur_mask, other=0.0)
        finite = (x == x) & (x < float("inf")) & (x > -float("inf"))
        x = tl.where(finite, x, 0.0)
        acc += x
    s = tl.sum(acc, axis=0)
    tl.store(OUT + pid, s)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = new_shape

    def forward(self, x):
        M = x.shape[0]
        N = x.numel() // M
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 256
        _nansum_row_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
