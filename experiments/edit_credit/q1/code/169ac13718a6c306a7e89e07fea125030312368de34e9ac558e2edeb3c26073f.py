import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_pixel_kernel(X, Out, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    hw = H * W
    b = pid // hw
    pos = pid % hw
    x_base = X + b * (C * hw) + pos
    best_val = float("-inf")
    best_idx = C
    for c in tl.static_range(C):
        x = tl.load(x_base + c * hw).to(tl.float32)
        s = x * tl.sigmoid(x)
        if s > best_val:
            best_val = s
            best_idx = c
    tl.store(Out + pid, best_idx)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B * H * W,), dtype=torch.int64, device=x.device)
        grid = (B * H * W,)
        _silu_argmax_pixel_kernel[grid](x, out, C, H, W)
        return out.view(B, H, W)
