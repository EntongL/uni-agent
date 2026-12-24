import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(x_ptr, out_ptr,
                        HW,
                        BLOCK_H: tl.constexpr):
    # x is contiguous (B, K=3, H, W); element (b,k,hw) at b*3*HW + k*HW + hw
    # out[b,hw] = sinc(max over k)  where sinc(z)=sin(pi z)/(pi z)
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)
    hw_base = pid_hw * BLOCK_H
    offs_h = tl.arange(0, BLOCK_H)
    mask = offs_h < (HW - hw_base)
    hw = hw_base + offs_h

    base = pid_b * 3 * HW + hw
    x0 = tl.load(x_ptr + base, mask=mask)
    x1 = tl.load(x_ptr + base + HW, mask=mask)
    x2 = tl.load(x_ptr + base + 2 * HW, mask=mask)

    m01 = tl.maximum(x0, x1)
    m = tl.maximum(m01, x2)
    xf = m.to(tl.float64)

    PI = 3.14159265358979323846264338327950288
    ax = tl.abs(xf)
    small = ax < 1e-7
    arg = tl.where(small, 1.0, PI * xf)
    ratio = tl.where(small, 1.0 - (PI * PI * xf * xf) / 6.0,
                     tl.sin(arg) / arg)
    ratio = tl.where(xf == 0.0, 1.0, ratio)

    tl.store(out_ptr + (pid_b * HW + hw), ratio, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, K, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        BLOCK_H = 256
        grid = (B, triton.cdiv(HW, BLOCK_H))
        _argmax_sinc_kernel[grid](x, out, HW, BLOCK_H=BLOCK_H)
        return out
