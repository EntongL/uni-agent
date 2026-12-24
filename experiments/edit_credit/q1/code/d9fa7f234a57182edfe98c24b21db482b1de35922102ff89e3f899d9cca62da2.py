import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        B, HW, K,
                        BLOCK_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    hw_base = pid_hw * BLOCK_H
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < (HW - hw_base)
    offs_k = tl.arange(0, K)

    # element (b, k, hw) lives at b*K*HW + k*HW + hw
    idx = (pid_b * K + offs_k[None, :]) * HW + hw_base + offs_h[:, None]
    x = tl.load(x_ptr + idx, mask=mask[:, None])

    # max value across channels; argmax only needs the value (float sinc, no cast)
    PI = 3.14159265358979323846
    amax = tl.max(x, axis=1)
    xf = amax.to(tl.float32)
    ax = tl.abs(xf)
    small = ax < 1e-7
    arg = tl.where(small, 1.0, PI * xf)
    ratio = tl.where(small, 1.0 - (PI * PI * xf * xf) / 6.0,
                     tl.sin(arg) / arg)
    ratio = tl.where(xf == 0.0, 1.0, ratio)

    tl.store(out_ptr + (pid_b * HW + hw_base) + offs_h, ratio, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, K, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), dtype=x.dtype, device=x.device)
        BLOCK_H = 128
        grid = (B, triton.cdiv(HW, BLOCK_H))
        _argmax_sinc_kernel[grid](x, out, B, HW, K, BLOCK_H=BLOCK_H)
        return out
