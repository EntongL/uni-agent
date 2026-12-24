import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_2d(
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


@triton.jit
def _mean_dim1_4d(
    X, OUT, mean_val,
    B, C, HW,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HW

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for c in range(0, C):
        ptr = X + (c * HW) + cols
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        acc += x

    acc = acc / C + mean_val
    tl.store(OUT + cols, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        mean_val = self.mean.item()
        if self.mean_dim == 1 and x.dim() == 2:
            M, N = x.shape
            out = torch.empty((N,), dtype=x.dtype, device=x.device)
            BLOCK_M = 8
            BLOCK_N = 64
            _mean_dim1_2d[(triton.cdiv(N, BLOCK_N),)](
                x, out, mean_val, M, N,
                BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            )
            return out

        if self.mean_dim == 1 and x.dim() == 4:
            B, C, H, W = x.shape
            HW = H * W
            out = torch.empty((B, HW), dtype=x.dtype, device=x.device)
            BLOCK = 64
            _mean_dim1_4d[(triton.cdiv(HW, BLOCK),)](
                x, out, mean_val, B, C, HW,
                BLOCK=BLOCK,
            )
            return out

        # Fallback: reduce over the flattened first dim (covers other shapes)
        M, N = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_M = 8
        BLOCK_N = 64
        _mean_dim1_2d[(triton.cdiv(N, BLOCK_N),)](
            x, out, mean_val, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
