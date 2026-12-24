import torch
import triton
import triton.language as tl


@triton.jit
def _diag_partial_kernel(X, PARTIAL_SUM, PARTIAL_CNT, M, N,
                         BM: tl.constexpr, BN: tl.constexpr):
    # Each program handles a BM x BN tile of the (M, N) matrix at block (pid_m, pid_n).
    # Contributes diagonal elements where local row == local col AND global row == global col.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM
    rn = pid_n * BN
    offs_m = rm + tl.arange(0, BM)
    offs_n = rn + tl.arange(0, BN)
    # global row index == offs_m, global col index == offs_n
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    # diagonal condition: global row == global col  =>  offs_m == offs_n
    diag_cond = (offs_m[:, None] == offs_n[None, :]) & mask2d
    xptr = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=diag_cond, other=0.0)
    sel = tl.where(diag_cond, x, 0.0)
    tile_sum = tl.sum(sel)
    tile_cnt = tl.sum(tl.where(diag_cond, 1.0, 0.0))
    tl.store(PARTIAL_SUM + pid_m * tl.num_programs(1) + pid_n, tile_sum)
    tl.store(PARTIAL_CNT + pid_m * tl.num_programs(1) + pid_n, tile_cnt)


@triton.jit
def _reduce_kernel(PARTIAL_SUM, PARTIAL_CNT, OUT, NP, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NP
    s = tl.sum(tl.load(PARTIAL_SUM + offs, mask=mask, other=0.0))
    c = tl.sum(tl.load(PARTIAL_CNT + offs, mask=mask, other=0.0))
    mean = s / c
    tl.store(OUT, mean)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x2 = x.contiguous()
        M = x2.shape[0]
        N = x2.shape[1]
        dev = x2.device
        BM = 16
        BN = 16
        grid_m = triton.cdiv(M, BM)
        grid_n = triton.cdiv(N, BN)
        np = grid_m * grid_n
        part_sum = torch.empty((np,), device=dev, dtype=x2.dtype)
        part_cnt = torch.empty((np,), device=dev, dtype=x2.dtype)
        out = torch.empty((), device=dev, dtype=x2.dtype)
        _diag_partial_kernel[(grid_m, grid_n)](x2, part_sum, part_cnt, M, N,
                                               BM=BM, BN=BN)
        RB = triton.next_power_of_2(max(1, np))
        _reduce_kernel[(1,)](part_sum, part_cnt, out, np, BLOCK_SIZE=RB)
        return out
