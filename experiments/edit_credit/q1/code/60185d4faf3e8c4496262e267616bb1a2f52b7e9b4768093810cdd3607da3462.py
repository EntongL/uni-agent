import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_glu_kernel(
    x_ptr,          # pointer to input tensor (M, K), contiguous
    out_ptr,        # pointer to output tensor (M, K//2), contiguous
    M, K,           # input dims (K even)
    H,              # K // 2
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)

    m_mask = offs_m < M
    h_mask = offs_h < H
    mask2 = m_mask[:, None] & h_mask[None, :]

    # left half: x[m, h]
    left_off = offs_m[:, None] * K + offs_h[None, :]
    left = tl.load(x_ptr + left_off, mask=mask2, other=0.0)
    left = tl.ceil(left)

    # right half: x[m, h + H]
    right_off = offs_m[:, None] * K + (offs_h[None, :] + H)
    right = tl.load(x_ptr + right_off, mask=mask2, other=0.0)
    right = tl.ceil(right)

    sig = tl.sigmoid(right)
    res = left * sig

    out_off = offs_m[:, None] * H + offs_h[None, :]
    tl.store(out_ptr + out_off, res, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        H = K // 2
        out = torch.empty((M, H), dtype=x.dtype, device=x.device)

        BLOCK_M = 16
        BLOCK_H = 32

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(H, BLOCK_H))
        _ceil_glu_kernel[grid](x, out, M, K, H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H)
        return out
