import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_4d(
    X, OUT, mean_val,
    C, W,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    pid_w = tl.program_id(1)
    cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask_w = cols < W

    base = b * C * W
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for c in range(0, C):
        ptr = X + base + (c * W) + cols
        x = tl.load(ptr, mask=mask_w, other=0.0).to(tl.float32)
        acc += x

    acc = acc / C + mean_val
    tl.store(OUT + b * W + cols, acc, mask=mask_w)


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


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        mean_val = self.mean.item()

        if self.mean_dim == 1 and x.dim() == 4:
            B, C, H, W = x.shape
            out = torch.empty((B, W), dtype=x.dtype, device=x.device)
            BLOCK_W = 64
            _mean_dim1_4d[(B, triton.cdiv(W, BLOCK_W))](
                x, out, mean_val, C, W, BLOCK_W=BLOCK_W,
            )
            return out

        # 2D (or fallback): reduce over the flattened first dim -> (N,)
        M, N = x.shape
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_M = 8
        BLOCK_N = 64
        _mean_dim1_2d[(triton.cdiv(N, BLOCK_N),)](
            x, out, mean_val, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
