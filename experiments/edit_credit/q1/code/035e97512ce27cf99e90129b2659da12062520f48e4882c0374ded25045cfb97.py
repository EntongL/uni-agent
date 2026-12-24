import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr, s0_ptr, s1_ptr, B, H, W,
                 SB: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr):
    pid = tl.program_id(0)
    offs_b = tl.arange(0, SB)
    offs_h = tl.arange(0, SH)
    offs_w = tl.arange(0, SW)

    s0 = tl.load(s0_ptr + offs_b)
    s1 = tl.load(s1_ptr + offs_h)

    # scalar block coordinates (no cross-lane div/mod -> exact 32-bit math)
    sb = pid % B
    tmp = pid // B
    sh = tmp % H
    sw = tmp // H

    # per-element dim0/dim1 source indices (elementwise tl.where; no gather)
    dst_b = sb + offs_b
    dst_h = sh + offs_h
    dst_w = sw + offs_w
    src_b = dst_b - s0
    src_b = tl.where(src_b < 0, src_b + B, src_b)
    src_b = tl.where(src_b >= B, src_b - B, src_b)
    src_h = dst_h + s1
    src_h = tl.where(src_h < 0, src_h + H, src_h)
    src_h = tl.where(src_h >= H, src_h - H, src_h)

    src = src_b * (H * W) + src_h * W + dst_w
    x = tl.load(x_ptr + src)
    dst = dst_b * (H * W) + dst_h * W + dst_w
    tl.store(y_ptr + dst, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        if torch.is_tensor(shift):
            s = shift.detach().to(dtype=torch.int64).reshape(-1)
            self.s0_cpu = s[:1].clone().contiguous()
            self.s1_cpu = s[1:2].clone().contiguous() if s.numel() >= 2 else torch.zeros(1, dtype=torch.int64)
        elif isinstance(shift, (list, tuple)):
            self.s0_cpu = torch.tensor([int(shift[0])], dtype=torch.int64)
            self.s1_cpu = torch.tensor([int(shift[1])], dtype=torch.int64)
        else:
            self.s0_cpu = torch.tensor([int(shift)], dtype=torch.int64)
            self.s1_cpu = torch.zeros(1, dtype=torch.int64)

    def forward(self, x):
        B, H, W = x.shape
        dev = x.device
        s0 = self.s0_cpu.to(dev)
        s1 = self.s1_cpu.to(dev)
        y = torch.empty_like(x)
        SB, SH, SW = 1, 1, 1
        while W > SW and W // SW % 2 == 0:
            SW *= 2
        while H > SH and H // SH % 2 == 0:
            SH *= 2
        while B > SB and B // SB % 2 == 0:
            SB *= 2
        grid = (B * H * W // (SB * SH * SW),)
        _roll_kernel[grid](x, y, s0, s1, B, H, W, SB=SB, SH=SH, SW=SW)
        return y
