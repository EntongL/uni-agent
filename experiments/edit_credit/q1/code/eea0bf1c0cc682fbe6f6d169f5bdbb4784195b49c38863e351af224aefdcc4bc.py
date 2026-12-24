import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardsigmoid_mean_nchw_kernel(x_ptr, out_ptr, B: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    # Assume NCHW layout: x[b, c, h, w] at b*(C*H*W) + c*(H*W) + h*W + w
    # out[b, c] at b*C + c
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    base = b * C * H * W + c * H * W
    total = 0.0
    for i in range(0, H, BLOCK):
        for j in range(0, W):
            idx = base + (i + tl.arange(0, BLOCK)) * W + j
            vals = tl.load(x_ptr + idx)
            hs = tl.minimum(tl.maximum(vals * 0.2 + 0.5, 0.0), 1.0)
            total += tl.sum(hs)
    result = total / (H * W)
    tl.store(out_ptr + pid, result)


class ModelNew(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty(B, C, device=x.device, dtype=x.dtype)
        _hardsigmoid_mean_nchw_kernel[(B * C,)](x, out, B, C, H, W, BLOCK=32)
        return out
