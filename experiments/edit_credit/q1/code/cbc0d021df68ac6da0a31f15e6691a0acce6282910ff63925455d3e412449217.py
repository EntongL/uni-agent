import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_sum(x_ptr, out_ptr, M, N,
                TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 0 -> out (N,).

    Launched as a 2D grid (num_m_tiles, num_n_tiles). Each program loads a
    2D tile of x, reduces the whole tile to a scalar, and the program owning a
    given output column (pid_m == 0) stores it into out.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    tile = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)
    acc = tl.sum(tile)
    is_own = (pid_m == 0) & mask_n
    tl.store(out_ptr + offs_n, acc, mask=is_own)


@triton.jit
def _reduce_sum_t(x_ptr, out_ptr, M, N,
                  TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 1 -> out (M,).

    Launched as a 2D grid (num_m_tiles, num_n_tiles). Each program loads a
    2D tile of x, reduces the whole tile to a scalar, and the program owning a
    given output row (pid_n == 0) stores it into out.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    tile = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask2d)
    acc = tl.sum(tile)
    is_own = (pid_n == 0) & mask_m
    tl.store(out_ptr + offs_m, acc, mask=is_own)


def _pick_tile(total, cap):
    if total <= cap:
        return total, 1
    for t in range(1, total + 1):
        if total % t == 0 and t <= cap:
            return t, total // t
    return total, 1


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = int(shape[0])
        N = int(shape[1])
        CAP = 16
        TM, PN = _pick_tile(N, CAP)
        TN, PM = _pick_tile(M, CAP)
        if self.dim == 0:
            out = torch.empty((N,), device=x.device, dtype=torch.float32)
            _reduce_sum[(PM, PN)](x, out, M, N, TILE_M=TN, TILE_N=TM)
        else:
            out = torch.empty((M,), device=x.device, dtype=torch.float32)
            _reduce_sum_t[(PM, PN)](x, out, M, N, TILE_M=TN, TILE_N=TM)
        return out
