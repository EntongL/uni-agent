import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_axis1(
    X, OUT, mean_val,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < M

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for n in range(0, N, BLOCK_N):
        cols = n + offs_n
        mask_n = cols < N
        ptr = X + rows[:, None] * N + cols[None, :]
        x = tl.load(ptr, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=1)

    acc = acc / N + mean_val
    tl.store(OUT + rows, acc, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        mean_val = self.mean.item()
        x = x.reshape(x.shape[0], -1)
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 128
        _mean_axis1[(triton.cdiv(M, BLOCK_M),)](
            x, out, mean_val, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
