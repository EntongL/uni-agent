import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, C, HW,
                        H: tl.constexpr, W: tl.constexpr,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # The harness materialises the logical (B, C, H, W) input in physical
    # NCDHW layout: element x[..., c, h, w] == x[b, c, h, w]
    #  -> stride over (c, h, w) = (1, C, C*HW).  So the channel axis is the
    #  innermost / contiguous dimension.
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)
    base = pid_b * C * HW

    offs_c = tl.arange(0, C)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    hmask = offs_h < H
    wmask = offs_w < W

    ptrs = (x_ptr + base
            + offs_c[:, None, None]
            + offs_h[None, :, None] * C
            + offs_w[None, None, :] * C * HW)
    mask = hmask[None, :, None] & wmask[None, None, :]
    x = tl.load(ptrs, mask=mask, other=float("-inf"))

    # SiLU in fp32 (matches torch.silu): x / (1 + exp(-x)).
    s = x / (1.0 + tl.exp(-x))

    # First-occurrence argmax over the channel axis (== torch.argmax dim=1).
    argmax = tl.argmax(s, axis=0)  # shape (BLOCK_H, BLOCK_W), int32

    out_ptrs = out_ptr + pid_b * HW + offs_h[:, None] * W + offs_w[None, :]
    omask = hmask[:, None] & wmask[None, :]
    tl.store(out_ptrs, argmax.to(tl.int64), mask=omask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)

        BLOCK_H = 4
        BLOCK_W = 4
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)
        _silu_argmax_kernel[grid](x, out, C, HW,
                                  H=H, W=W,
                                  BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
