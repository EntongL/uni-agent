import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_nansum_kernel(X, Out, M, N, SB, SN, BLOCK_SIZE: tl.constexpr):
    # Reduce nansum along the last axis (dim 1) of a 2-D tensor X (M, N).
    # X may be non-contiguous (SB/SN are element strides), so the reshape is
    # honoured through explicit strides and the reduction is computed in Triton.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptrs = X + row * SB + offs * SN
    x = tl.load(ptrs, mask=mask, other=0.0)
    valid = tl.isfinite(x)
    total = tl.sum(tl.where(valid, x, 0.0), axis=0)
    cnt = tl.sum(tl.where(valid, 1.0, 0.0), axis=0)
    out = tl.where(cnt > 0.0, total / cnt, tl.where(valid, float("nan"), 0.0))
    tl.store(Out + row, out)


class ModelNew(nn.Module):
    def __init__(self, new_shape):
        super().__init__()
        self.new_shape = tuple(int(s) for s in new_shape)

    def forward(self, x):
        y = x.reshape(self.new_shape)
        if y.dim() == 2:
            M, N = y.shape
            out = torch.empty(M, dtype=y.dtype, device=y.device)
            SB, SN = y.stride()
            BLOCK_SIZE = triton.next_power_of_2(max(1, N))
            _row_nansum_kernel[(M,)](y, out, M, N, SB, SN, BLOCK_SIZE=BLOCK_SIZE)
            return out
        return torch.nansum(y, dim=1)
