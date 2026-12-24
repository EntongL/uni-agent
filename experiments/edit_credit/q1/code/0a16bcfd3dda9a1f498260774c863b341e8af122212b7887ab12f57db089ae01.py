import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_exp_kernel(X, Out,
                    M, H,
                    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

    mask_m = offs_m < M
    mask_h = offs_h < H
    mask = mask_m[:, None] & mask_h[None, :]

    # X is (M, 2H) contiguous; out is (M, H)
    x1 = tl.load(X + offs_m[:, None] * (2 * H) + offs_h[None, :], mask=mask)
    x2 = tl.load(X + offs_m[:, None] * (2 * H) + H + offs_h[None, :], mask=mask)

    sig = tl.sigmoid(x2)
    y = x1 * sig
    y = tl.exp(y)

    tl.store(Out + offs_m[:, None] * H + offs_h[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        H = shape[-1] // 2
        M = x.numel() // (2 * H)
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_H = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
        _glu_exp_kernel[grid](x, out, M, H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)

        return out.view(shape[:-1] + (H,))
