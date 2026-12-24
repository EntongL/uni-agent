import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_kernel(
    X, OUT,
    B, N, S,
    BLOCK_B: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)

    mask_b = offs_b < B
    mask_s = offs_s < S
    mask = mask_b[:, None] & mask_s[None, :]

    # GLU dim=1: x = x[..., :N/2] * sigmoid(x[..., N/2:])
    base = offs_b[:, None] * N
    a = tl.load(X + base + offs_s[None, :], mask=mask, other=0.0)
    b = tl.load(X + base + (N // 2) + offs_s[None, :], mask=mask, other=0.0)
    res = a * tl.sigmoid(b)

    tl.store(OUT + offs_b[:, None] * S + offs_s[None, :], res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size

    def forward(self, x):
        B, N = x.shape
        S = self.index_size
        x = x.contiguous()
        out = torch.empty((B, S), dtype=x.dtype, device=x.device)

        BLOCK_B = 8
        BLOCK_S = 64
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(S, BLOCK_S))
        _glu_index_kernel[grid](x, out, B, N, S, BLOCK_B=BLOCK_B, BLOCK_S=BLOCK_S)
        return out
