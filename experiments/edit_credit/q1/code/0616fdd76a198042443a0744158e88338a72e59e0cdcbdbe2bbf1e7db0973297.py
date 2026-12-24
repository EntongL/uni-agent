import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nansum_rows_kernel(X, Out, M, K, BM: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    row0 = pid_m * BM
    rows = row0 + tl.arange(0, BM)
    rmask = rows < M
    acc = tl.zeros((BM,), dtype=X.dtype.element_ty)
    for kb in tl.range(0, K, BK):
        cols = kb + tl.arange(0, BK)
        cmask = cols < K
        idx = rows[:, None] * K + cols[None, :]
        mask = rmask[:, None] & cmask[None, :]
        vals = tl.load(X + idx, mask=mask, other=0.0)
        acc += tl.sum(vals, axis=1)
    tl.store(Out + rows, acc, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(int(s) for s in new_shape)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BK = 64
        BM = 1
        grid = (triton.cdiv(M, BM),)
        _nansum_rows_kernel[grid](x, out, M, K, BM=BM, BK=BK)
        return out
