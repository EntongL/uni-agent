import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr,
                        HW,
                        BLOCK_H: tl.constexpr,
                        BLOCK_W: tl.constexpr,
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

    # SiLU: x * sigmoid(x)
    sig = 1.0 / (1.0 + tl.exp(-x))
    s = x * sig

    # Per-channel cumulative max along the channel axis (c=0 keeps its own value).
    prev = tl.max(s, axis=1)[:, 1:, :]
    cur = s[:, 1:, :]
    cum = tl.max(prev, cur)
    first = cur > prev
    idx = tl.where(first, offs_c[None, 1:, None], C)
    argmax = tl.min(idx, axis=0)

    out_ptrs = out_ptr + pid_b * HW + offs_h[:, None] * C + offs_w[None, :]
    tl.store(out_ptrs, argmax.to(out_ptr.dtype.element_ty))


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
