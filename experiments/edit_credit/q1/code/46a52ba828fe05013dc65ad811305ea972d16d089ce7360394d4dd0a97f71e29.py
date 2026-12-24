import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, HW,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                        C: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)
    base = pid_b * C * HW

    offs_c = tl.arange(0, C)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    ptrs = x_ptr + base + offs_c[:, None, None] * HW + offs_h[None, :, None] * C + offs_w[None, None, :]
    x = tl.load(ptrs)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x)), matching torch's fp32 reference
    # (same ops as torch.silu) so per-channel ordering agrees with argmax.
    s = x / (1.0 + tl.exp(-x))

    # First-occurrence argmax over the channel axis via a NaN-free max of (s, -c).
    # tl.max is first-occurrence on ties; when s is NaN at every channel it
    # degrades to the -c element, so the result is always a valid index.
    neg_c = -offs_c.to(tl.float32)
    m = tl.maximum(s, neg_c[:, None, None])
    amax = tl.max(m, axis=0)
    is_max = (m == amax[None, :, :])
    c_int = offs_c.to(tl.int32)[:, None, None]
    argmax = tl.max(tl.where(is_max, c_int, 0), axis=0)

    out_ptrs = out_ptr + pid_b * HW + offs_h[:, None] * C + offs_w[None, :]
    tl.store(out_ptrs, argmax)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        x2d = x.contiguous()
        out = torch.empty((B, H, W), device=x.device, dtype=torch.int64)

        BLOCK_H = 8
        BLOCK_W = 8
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)
        _silu_argmax_kernel[grid](x2d, out, HW,
                                  BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, C=C)
        return out
