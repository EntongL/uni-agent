import torch
import triton
import triton.language as tl


@triton.jit
def _scan_tile_kernel(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rc = tl.arange(0, BN)
    rr = pid * BM + rm
    mr = rr < M
    base = X + rr[:, None] * N + rc[None, :]
    base_o = OUT + rr[:, None] * N + rc[None, :]
    c = tl.load(base, mask=(mr[:, None]) & (rc[None, :] < N), other=0.0)
    c = tl.cos(c)
    inc = tl.cumsum(c, 0)
    tl.store(base_o, inc, mask=(mr[:, None]) & (rc[None, :] < N))


@triton.jit
def _scan_tile_1row_kernel(X, OUT, N, BN: tl.constexpr):
    rc = tl.arange(0, BN)
    c = tl.load(X + rc, mask=(rc < N), other=0.0)
    c = tl.cos(c)
    tl.store(OUT + rc, c, mask=(rc < N))


@triton.jit
def _scan_col_kernel(X, OUT, M, N, BM: tl.constexpr):
    col = tl.program_id(0)
    base_x = X + col
    base_o = OUT + col
    for start in range(0, M, BM):
        offs = start + tl.arange(0, BM)
        msk = offs < M
        c = tl.load(base_x + offs * N, mask=msk, other=0.0)
        c = tl.cos(c)
        tl.store(base_o + offs * N, tl.cumsum(c, 0), mask=msk)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        if M == 1:
            BN = max(16, triton.next_power_of_2(N))
            _scan_tile_1row_kernel[(1,)](x, out, N, BN=BN)
        elif N == 1:
            _scan_col_kernel[(1,)](x, out, M, N, BM=256)
        else:
            BM = min(256, M)
            BN = max(16, triton.next_power_of_2(N))
            _scan_tile_kernel[(M // BM,)](x, out, M, N, BM=BM, BN=BN)
        return out
