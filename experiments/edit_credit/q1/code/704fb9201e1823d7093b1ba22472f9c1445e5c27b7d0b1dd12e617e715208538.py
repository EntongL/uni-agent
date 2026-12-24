import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_pixel_kernel(X, Out, Total, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    hw = H * W
    for start in range(pid, Total, nprog):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < Total
        b = offs // hw
        pos = offs % hw
        x_base = X + b * (C * hw) + pos
        best_val = tl.full((BLOCK,), float("-inf"), tl.float32)
        best_idx = tl.full((BLOCK,), C, tl.int32)
        for c in tl.static_range(C):
            x = tl.load(x_base + c * hw, mask=mask).to(tl.float32)
            s = x * tl.sigmoid(x)
            m = s > best_val
            best_val = tl.where(m, s, best_val)
            best_idx = tl.where(m, tl.full((BLOCK,), c, tl.int32), best_idx)
        tl.store(Out + offs, best_idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        Total = B * H * W
        out = torch.empty((Total,), dtype=torch.int64, device=x.device)
        BLOCK = 256
        grid = (256,)
        _silu_argmax_pixel_kernel[grid](x, out, Total, C, H, W, BLOCK=BLOCK)
        return out.view(B, H, W)
