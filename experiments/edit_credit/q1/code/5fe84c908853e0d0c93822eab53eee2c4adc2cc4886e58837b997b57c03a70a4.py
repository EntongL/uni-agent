import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_kernel(X, Out, M, N, BLK_N: tl.constexpr):
    # One program handles one column-block of BLK_N columns.
    # Sequential scan over all M rows; cumprod along dim0 is independent per column,
    # so splitting columns across programs is valid.
    pid_n = tl.program_id(0)
    n0 = pid_n * BLK_N
    offs_n = n0 + tl.arange(0, BLK_N)
    nmask = offs_n < N

    for r in range(M):
        ptr = X + r * N + offs_n
        x = tl.load(ptr, mask=nmask, other=0.0)
        if r == 0:
            prod = x
        else:
            prev_ptr = Out + (r - 1) * N + offs_n
            prev = tl.load(prev_ptr, mask=nmask, other=0.0)
            prod = prev * x
        optr = Out + r * N + offs_n
        tl.store(optr, prod, mask=nmask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        ndim = x.dim()

        if ndim == 1:
            M = x.shape[0]
            N = 1
            x2 = x.reshape(M, 1)
        elif ndim == 2:
            M = x.shape[0]
            N = x.shape[1]
            x2 = x
        else:
            M = shape[0]
            N = 1
            for d in shape[1:]:
                N *= int(d)
            x2 = x.reshape(M, N)

        out2 = torch.empty_like(x2)

        BLK_N = max(1, triton.next_power_of_2(N))
        ncol_blocks = (N + BLK_N - 1) // BLK_N
        # Cap programs; each program still scans full M so splitting is safe.
        if ncol_blocks > 2048:
            BLK_N = 1
            ncol_blocks = N
            # further cap: process at most 2048 column-programs per launch is overkill;
            # N here is small in practice. Keep simple single launch.
        grid = (ncol_blocks,)
        _cumprod_dim0_kernel[grid](x2, out2, M, N, BLK_N=BLK_N)

        if ndim == 1:
            return out2.reshape(shape)
        elif ndim == 2:
            return out2
        else:
            return out2.reshape(shape)
