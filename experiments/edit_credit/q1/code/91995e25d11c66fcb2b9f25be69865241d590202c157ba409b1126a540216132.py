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
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    max_val = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=x_ptr.dtype.element_ty)
    best = tl.full((BLOCK_H, BLOCK_W), 0, dtype=out_ptr.dtype.element_ty)

    for c in tl.static_range(C):
        offs_c = tl.full((BLOCK_H, BLOCK_W), c, dtype=tl.int32)
        ptrs = x_ptr + base + c * HW + offs_h[:, None] * C + offs_w[None, :]
        x = tl.load(ptrs)

        # SiLU: x * sigmoid(x)
        sig = 1.0 / (1.0 + tl.exp(-x))
        s = x * sig

        # First-occurrence argmax over channels.
        is_better = s > max_val
        max_val = tl.where(is_better, s, max_val)
        best = tl.where(is_better, offs_c, best)

    out_ptrs = out_ptr + pid_b * HW + offs_h[:, None] * C + offs_w[None, :]
    tl.store(out_ptrs, best)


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
