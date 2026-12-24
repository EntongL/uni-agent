import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_2d_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(tril_mask, x, 0.0)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], x, mask=mask)


@triton.jit
def _relu_tril_4d_kernel(X, Out, HW, W, BLOCK_SIZE: tl.constexpr):
    # 2-D grid: dim0 = matrix index m in [0, M), dim1 = HW tile t in [0, HW_TILES)
    m = tl.program_id(0)
    t = tl.program_id(1)
    base = t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = base < HW
    offs = m * HW + base
    x = tl.load(X + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    r = base // W
    c = base % W
    x = tl.where(r >= c, x, 0.0)
    tl.store(Out + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 64
        if x.dim() == 4:
            B, C, H, W = x.shape
            HW = H * W
            HW_TILES = triton.cdiv(HW, BLOCK_SIZE)
            M = B * C
            _relu_tril_4d_kernel[(M, HW_TILES)](
                x, out, HW, W, BLOCK_SIZE=BLOCK_SIZE
            )
        else:
            M, N = x.shape
            _relu_tril_2d_kernel[(triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))](
                x, out, M, N, BLOCK_SIZE=BLOCK_SIZE
            )
        return out
