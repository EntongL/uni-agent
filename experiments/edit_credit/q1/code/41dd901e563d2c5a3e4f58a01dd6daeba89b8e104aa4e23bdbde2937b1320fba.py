import torch
import triton
import triton.language as tl


@triton.jit
def _kern(X, Y, N, M, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = rm < M
    mn = rn < N
    cm = mm[:, None] & mn[None, :]

    # natural log of each element, then a 2D cumulative sum along the row axis
    a = tl.load(X + rm[:, None] * N + rn[None, :], mask=cm, other=1.0)
    v = tl.log(a)
    v = tl.where(mm[:, None], v, 0.0)
    out = tl.cumsum(v, axis=0)

    tl.store(Y + rm[:, None] * N + rn[None, :], out, mask=cm)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, N = x.shape
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 128
        if N < BLOCK_N:
            BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 32
        _kern[(triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))](
            x, y, N, M, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return y
