import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _ge_mask_kernel(X, OUT, M, N, THRESH, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < (M * N)
    x = tl.load(X + offs, mask=m)
    tl.store(OUT + offs, x >= THRESH, mask=m)


@triton.jit
def _argsort_p2_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # one program per row; N is a power of two == BLOCK_SIZE (no mask needed)
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    row = pid * N + offs
    x = tl.load(X + row)
    key = x.to(tl.float64) * BLOCK_SIZE + offs.to(tl.float64)  # stable: pos in low bits
    skey = tl.sort(key)
    tl.store(OUT + row, (skey % BLOCK_SIZE).to(tl.int64))


@triton.jit
def _argsort_1row_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # one program per row; N not a power of two -> masked sort over BLOCK_SIZE
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    rmask = offs < N
    row = pid * N + offs
    x = tl.load(X + row, mask=rmask, other=float('-inf'))
    # float64 stable key; -inf rows never win the low-position tiebreaks for
    # valid entries because -inf*BLOCK+pos < any finite value*BLOCK.
    key = x.to(tl.float64) * BLOCK_SIZE + offs.to(tl.float64)
    skey = tl.sort(key)
    idx = (skey % BLOCK_SIZE).to(tl.int64)
    tl.store(OUT + row, idx, mask=rmask)


class ModelNew(nn.Module):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        threshold = self.threshold
        if x.dim() == 1:
            x2 = x.unsqueeze(0)
            squeeze = True
        else:
            x2 = x
            squeeze = False
        M, N = x2.shape
        x2c = x2.contiguous()
        dev = x2.device

        mask2 = torch.empty((M, N), dtype=torch.bool, device=dev)
        idx = torch.empty((M, N), dtype=torch.int64, device=dev)

        MN = M * N
        MB = 256
        _ge_mask_kernel[(triton.cdiv(MN, MB),)](x2c, mask2, M, N, threshold, BLOCK_SIZE=MB)

        if (N & (N - 1)) == 0:
            _argsort_p2_kernel[(M,)](x2c, idx, M, N, BLOCK_SIZE=N)
        else:
            BS = 1
            while BS < N:
                BS *= 2
            _argsort_1row_kernel[(M,)](x2c, idx, M, N, BLOCK_SIZE=BS)

        if squeeze:
            return mask2[0], idx[0]
        return mask2, idx
