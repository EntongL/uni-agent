import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_sum(x_ptr, out_ptr, M, N,
                TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 0 -> out (N,).

    Each program covers a (TILE_M, TILE_N) tile of x. The tile is read with a
    valid/zero branch so out-of-bounds lanes contribute exactly 0 and the fp16
    values are promoted to fp32 inside the kernel (no separate conversion
    pass). Every program adds its per-column tile sums to the owning output
    columns through an atomic f32 add; the owning columns are pre-zeroed, so
    after all programs finish out[n] == sum over m of x[m, n].
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    valid = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.where(valid, tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :]), 0.0)
    acc = tl.sum(tile, axis=0)
    tl.atomic_add(out_ptr + offs_n, acc, mask=offs_n < N)


@triton.jit
def _reduce_sum_t(x_ptr, out_ptr, M, N,
                  TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    """Sum a 2D (M, N) tensor along dim 1 -> out (M,).

    Each program covers a (TILE_M, TILE_N) tile of x. Values are promoted to
    fp32 inside the kernel through a valid/zero branch. Every program adds its
    per-row tile sums to the owning output rows through an atomic f32 add; the
    owning rows are pre-zeroed, so after all programs finish out[m] == sum
    over n of x[m, n].
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    valid = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.where(valid, tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :]), 0.0)
    acc = tl.sum(tile, axis=1)
    tl.atomic_add(out_ptr + offs_m, acc, mask=offs_m < M)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        M = int(shape[0])
        N = int(shape[1])
        if self.dim == 0:
            out = torch.zeros((N,), device=x.device, dtype=torch.float32)
            TM = min(M, 64)
            TN = max(1, N // 4)
            PM = (M + TM - 1) // TM
            PN = (N + TN - 1) // TN
            _reduce_sum[(PM, PN)](x, out, M, N, TILE_M=TM, TILE_N=TN)
        else:
            out = torch.zeros((M,), device=x.device, dtype=torch.float32)
            TM = max(1, M // 4)
            TN = min(N, 64)
            PM = (M + TM - 1) // TM
            PN = (N + TN - 1) // TN
            _reduce_sum_t[(PM, PN)](x, out, M, N, TILE_M=TM, TILE_N=TN)
        return out
