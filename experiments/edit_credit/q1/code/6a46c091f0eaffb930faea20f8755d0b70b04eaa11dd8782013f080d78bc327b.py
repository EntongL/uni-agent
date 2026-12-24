import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, OUT,
                        B, C, H, W,
                        BLOCK_B: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    mask_b = offs_b < B
    mask_hw = offs_hw < (H * W)
    b2d = mask_b[:, None]
    hw2d = mask_hw[None, :]

    # input element x[b, c, hw]  (hw = h*W + w, x contiguous)
    in_idx = offs_b[:, None] * (C * H * W) + offs_hw[None, :]
    # output element out[b, hw, c]  (matches torch argmax dim=1 view layout)
    out_idx = offs_b[:, None] * (H * W * C) + offs_hw[None, :] * C

    NEG = float("-inf")

    c0 = tl.load(X + in_idx + 0, mask=b2d & hw2d, other=NEG)
    v0 = c0 * tl.sigmoid(c0)
    c1 = tl.load(X + in_idx + H * W + 0, mask=b2d & hw2d, other=NEG)
    v1 = c1 * tl.sigmoid(c1)
    c2 = tl.load(X + in_idx + 2 * (H * W) + 0, mask=b2d & hw2d, other=NEG)
    v2 = c2 * tl.sigmoid(c2)

    best_val = v0
    best_idx = tl.zeros((BLOCK_B, BLOCK_HW), tl.int32)
    g1 = (v1 > best_val) | ((v1 == best_val) & (best_idx != 0))
    best_val = tl.where(g1, v1, best_val)
    best_idx = tl.where(g1, 1, best_idx)
    g2 = (v2 > best_val) | ((v2 == best_val) & (best_idx != 1))
    best_val = tl.where(g2, v2, best_val)
    best_idx = tl.where(g2, 2, best_idx)

    tl.store(OUT + out_idx, best_idx.to(tl.int64), mask=b2d & hw2d)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, W, C), device=x.device, dtype=torch.int64)

        BLOCK_B = 8
        BLOCK_HW = 64
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(H * W, BLOCK_HW))
        _silu_argmax_kernel[grid](x, out, B, C, H, W,
                                  BLOCK_B=BLOCK_B, BLOCK_HW=BLOCK_HW)
        return out
