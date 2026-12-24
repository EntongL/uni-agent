import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    X, OUT, mean_val,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = cols < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_m = tl.arange(0, BLOCK_M)
    for m in range(0, M, BLOCK_M):
        rows = m + offs_m
        mask_m = rows < M
        ptr = X + rows[:, None] * N + cols[None, :]
        x = tl.load(ptr, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=0)

    acc = acc / M + mean_val
    tl.store(OUT + cols, acc, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = self.flatten(x)
        if self.mean_dim == 1 and x.dim() == 2:
            M, N = x.shape
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            BLOCK_N = triton.next_power_of_2(N)
            BLOCK_M = 32
            mean_val = self.mean.item()
            _flatten_mean_kernel[(triton.cdiv(N, BLOCK_N),)](
                x, out, mean_val, M, N,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out

        # Fallback for other shapes / mean_dim values
        return torch.mean(x, dim=self.mean_dim) + self.mean
