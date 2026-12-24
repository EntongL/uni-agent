import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(X, OUT, B, H, W, BLOCK_SIZE: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_w = tl.arange(0, BLOCK_SIZE)
    mask_w = offs_w < W
    x_ptrs = X + (pid_b * H + pid_h) * W + offs_w
    x = tl.load(x_ptrs, mask=mask_w, other=0.0)
    keep = (offs_w >= pid_h) & mask_w
    x = tl.where(keep, x, 0.0)
    out_ptrs = OUT + pid_b * (H * W) + pid_h * W + offs_w
    tl.store(out_ptrs, x, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W = x.shape
        out = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        _triu_reshape_kernel[(B, H)](x, out, B, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
