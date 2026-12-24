import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr, s0_ptr, s1_ptr, B, H, W,
                 SB: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr):
    pid_bh = tl.program_id(0)
    offs_w = tl.arange(0, SW)
    offs_b = tl.arange(0, SB)
    offs_h = tl.arange(0, SH)

    s0 = tl.load(s0_ptr + offs_b)
    s1 = tl.load(s1_ptr + offs_h)

    # scalar (b, h) for the program block (exact 32-bit, no cross-lane div/mod)
    b = pid_bh % B
    h = pid_bh // B

    dst_b = b + offs_b
    dst_h = h + offs_h
    dst_w = offs_w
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
        _roll_kernel[(B * H,)](x, y, s0, s1, B, H, W, SB=1, SH=1, SW=W)
        return y
