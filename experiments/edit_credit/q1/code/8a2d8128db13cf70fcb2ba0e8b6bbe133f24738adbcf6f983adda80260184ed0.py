import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_small_c(x_ptr, out_ptr, HW,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                         C: tl.constexpr):
    # C <= 16 (fits a single tl.arange). First-occurrence argmax over channels.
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
    sig = tl.sigmoid(x)
    s = x * sig

    # First-occurrence argmax: smallest c holding the (per-row) max of s.
    # c==0 always satisfies the condition, so every position yields a valid index
    # even if every s in a row is NaN.
    cum = tl.cummax(s, axis=0)
    gt = s > cum
    is_first = tl.where(offs_c[None, :, None] == 0, True, ~gt)
    idx = tl.where(is_first, offs_c.to(tl.int32)[None, :, None], C)
    argmax = tl.min(idx, axis=0)

    out_ptrs = out_ptr + pid_b * HW + offs_h[:, None] * C + offs_w[None, :]
    tl.store(out_ptrs, argmax)


@triton.jit
def _silu_argmax_generic(x_ptr, out_ptr, HW,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                         C: tl.constexpr):
    # Fallback for C > 16: per-channel static loop.
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)
    base = pid_b * C * HW
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    best = tl.full((BLOCK_H, BLOCK_W), 0, dtype=tl.int32)
    max_val = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=x_ptr.dtype.element_ty)

    for c in tl.static_range(C):
        c_int = tl.full((BLOCK_H, BLOCK_W), c, dtype=tl.int32)
        ptrs = x_ptr + base + c * HW + offs_h[:, None] * C + offs_w[None, :]
        x = tl.load(ptrs)
        sig = tl.sigmoid(x)
        s = x * sig
        is_better = s > max_val
        max_val = tl.where(is_better, s, max_val)
        best = tl.where(is_better, c_int, best)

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
        if C <= 16:
            _silu_argmax_small_c[grid](x2d, out, HW,
                                       BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, C=C)
        else:
            _silu_argmax_generic[grid](x2d, out, HW,
                                       BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, C=C)
        return out
