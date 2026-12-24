import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, N, C, L, BLOCK_N: tl.constexpr):
    # X shape: (N, C, L), logsoftmax over dim=1 (C), then abs
    row = tl.program_id(0)
    C64 = C.to(tl.int64)
    L64 = L.to(tl.int64)
    base = row.to(tl.int64) * C64 * L64
    for l0 in range(0, L, BLOCK_N):
        offs_l = l0 + tl.arange(0, BLOCK_N)
        mask_l = offs_l < L
        offs_c = tl.arange(0, BLOCK_N)
        mask_c = offs_c < C
        ptr = base + offs_c[:, None].to(tl.int64) * L64 + offs_l[None, :].to(tl.int64)
        m = mask_c[:, None] & mask_l[None, :]
        x = tl.load(ptr, mask=m, other=float('-inf'))
        xmax = tl.max(x, axis=1)  # (BLOCK_N,)
        xshift = x - xmax[None, :]
        ex = tl.exp(xshift)
        denom = tl.sum(ex, axis=0)  # (BLOCK_N,)
        logv = xshift - tl.log(denom[None, :])
        out = tl.abs(logv)
        tl.store(ptr, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        N = shape[0] * shape[1] if len(shape) == 4 else shape[0]
        C = shape[-2]
        L = shape[-1]
        x2 = x.reshape(N, C, L)
        out = torch.empty_like(x2)
        BLOCK_N = 64
        _logsoftmax_abs_kernel[(N,)](
            x2, out, N, C, L, BLOCK_N=BLOCK_N
        )
        return out.reshape(shape)
