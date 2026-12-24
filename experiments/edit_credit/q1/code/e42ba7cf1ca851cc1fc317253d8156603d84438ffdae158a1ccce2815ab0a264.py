import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(Xp, Op, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    base = Xp + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(base, mask=mask2d, other=float('-inf'))

    # softmax over dim=1 (N axis)
    row_max = tl.max(x, 1)
    x_shifted = x - row_max[:, None]
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, 1)
    sm = exp_x / sum_exp[:, None]

    # extract column 0 and column 1
    col0 = tl.sum(tl.where(offs_n[None, :] == 0, sm, 0.0), 1)
    col1 = tl.sum(tl.where(offs_n[None, :] == 1, sm, 0.0), 1)

    res = (col0 > 0.5) | (col1 > 0.5)

    op = Op + offs_m
    tl.store(op, res, mask=mask_m)


def _pow2_ceil(v: int) -> int:
    # smallest power of two >= v for v >= 1, via bit_length (no loops / min / max)
    if v <= 1:
        return 1
    return 1 << (v - 1).bit_length()


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), dtype=torch.bool, device=x.device)

        # BLOCK_N must cover full reduction axis N in one tile: pow2 >= N
        BLOCK_N = _pow2_ceil(N)
        # BLOCK_M: pow2 tile over rows; cap single tile at 1024, grid covers remainder
        bm_full = _pow2_ceil(M)
        BLOCK_M = 1024 if bm_full > 1024 else bm_full
        if BLOCK_M < 1:
            BLOCK_M = 1

        grid_m = (M + BLOCK_M - 1) // BLOCK_M
        _softmax_logical_or_kernel[(grid_m,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
