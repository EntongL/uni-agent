import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(X, OUT,
                        B, HW,
                        BLOCK_B: tl.constexpr, BLOCK_HW: tl.constexpr):
    # x is contiguous (B, C, H, W).  We treat it as (B, C, HW) with HW = H*W.
    # For each (b, hw) we compute silu over the C=3 channels and take the
    # argmax channel index (0,1,2), matching the reference
    #   torch.argmax(F.silu(x), dim=1)  ->  shape (B, H*W)
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    offs_hw = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)

    mask_b = offs_b < B
    mask_hw = offs_hw < HW
    b2d = mask_b[:, None]
    hw2d = mask_hw[None, :]
    valid = b2d & hw2d

    # input element x[b, c, hw] is at flat offset b*(C*HW) + c*HW + hw  (C = 3)
    base = offs_b[:, None] * (3 * HW) + offs_hw[None, :]
    c0 = tl.load(X + base + 0, mask=valid, other=float("-inf"))
    c1 = tl.load(X + base + HW, mask=valid, other=float("-inf"))
    c2 = tl.load(X + base + 2 * HW, mask=valid, other=float("-inf"))

    v0 = c0 * tl.sigmoid(c0)
    v1 = c1 * tl.sigmoid(c1)
    v2 = c2 * tl.sigmoid(c2)

    best_val = v0
    best_idx = tl.zeros((BLOCK_B, BLOCK_HW), tl.int32)
    g1 = (v1 > best_val) | ((v1 == best_val) & (best_idx != 0))
    best_val = tl.where(g1, v1, best_val)
    best_idx = tl.where(g1, 1, best_idx)
    g2 = (v2 > best_val) | ((v2 == best_val) & (best_idx != 1))
    best_val = tl.where(g2, v2, best_val)
    best_idx = tl.where(g2, 2, best_idx)

    # out[b, hw] contiguous -> flat offset b*HW + hw
    tl.store(OUT + offs_b[:, None] * HW + offs_hw[None, :],
             best_idx.to(tl.int64), mask=valid)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, HW), device=x.device, dtype=torch.int64)

        BLOCK_B = 8
        BLOCK_HW = 64
        grid = (triton.cdiv(B, BLOCK_B), triton.cdiv(HW, BLOCK_HW))
        _silu_argmax_kernel[grid](x, out, B, HW,
                                  BLOCK_B=BLOCK_B, BLOCK_HW=BLOCK_HW)
        return out
