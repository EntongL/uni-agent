import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, OUT,
                         B, H, W,
                         C: tl.constexpr,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    hw_per_b = H * W
    hw0 = pid_hw * (BLOCK_H * BLOCK_W)

    hh = tl.arange(0, BLOCK_H)
    ww = tl.arange(0, BLOCK_W)
    hw_off = hw0 + hh[:, None] * W + ww[None, :]
    mask = (hh[:, None] < H) & (ww[None, :] < W)

    # x[b, c, h, w]
    base_b = X + pid_b * C * hw_per_b

    # --- argmax over classes for each (h,w) ---
    best_c = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.int32)
    best_val = tl.full((BLOCK_H, BLOCK_W), float("-inf"), dtype=tl.float32)
    for c in tl.static_range(C):
        ptrs = base_b + c * hw_per_b + hw_off
        xv = tl.load(ptrs, mask=mask, other=float("-inf"))
        # tanh(x) = (1 - e^{-2x}) / (1 + e^{-2x}); exact on the -inf sentinel
        e = tl.exp(-2.0 * xv)
        tv = (1.0 - e) / (1.0 + e)
        better = tv > best_val
        best_val = tl.where(better, tv, best_val)
        best_c = tl.where(better, c, best_c)

    # --- fill one-hot over the C output channels ---
    out_base = OUT + pid_b * C * hw_per_b
    for c in tl.static_range(C):
        out_off = out_base + c * hw_per_b + hw_off
        val = tl.where(best_c == c, 1, 0)
        tl.store(out_off, val.to(out_base.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, self.num_classes, H, W), dtype=x.dtype, device=x.device)
        BLOCK_H = 4
        BLOCK_W = 8
        grid = (B, triton.cdiv(H * W, BLOCK_H * BLOCK_W))
        _tanh_one_hot_kernel[grid](x, out, B, H, W,
                                   C=self.num_classes,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
