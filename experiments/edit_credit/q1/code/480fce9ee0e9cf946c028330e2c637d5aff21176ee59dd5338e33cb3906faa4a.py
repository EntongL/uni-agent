import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    x_row = tl.program_id(0)
    x_col = tl.program_id(1)
    offs_m = x_row * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = x_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(tril_mask, x, 0.0)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], x, mask=mask)


@triton.jit
def _relu_tril_4d_kernel(X, Out, B, C, H, W, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tile_id = tl.program_id(1)
    hw = H * W
    offs_hw = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_hw = offs_hw < hw
    r = offs_hw // W
    c = offs_hw % W
    x = tl.load(X + (pid_b * C + pid_c) * hw + offs_hw, mask=mask_hw, other=0.0)
    x = tl.maximum(x, 0.0)
    tril_mask = r >= c
    x = tl.where(tril_mask, x, 0.0)
    tl.store(Out + (pid_b * C + pid_c) * hw + offs_hw, x, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = 64
        if x.dim() == 4:
            B, C, H, W = x.shape
            hw = H * W
            num_tiles = triton.cdiv(hw, BLOCK_SIZE)
            _relu_tril_4d_kernel[(B * C, num_tiles)](
                x, out, B, C, H, W, BLOCK_SIZE=BLOCK_SIZE
            )
        else:
            M, N = x.shape
            _relu_tril_kernel[(triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))](
                x, out, M, N, BLOCK_SIZE=BLOCK_SIZE
            )
        return out
