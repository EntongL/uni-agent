import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr, B, H, W, s0, s1, s2,
                 SW: tl.constexpr):
    # grid = B*H programs; per program a scalar (b, h) and a W-vector.
    # div/mod only on the scalar program id (exact 32-bit); per-lane ops are +,-,*,%.
    pid = tl.program_id(0)
    offs_w = tl.arange(0, SW)

    b = pid % B
    h = pid // B

    dst_b = b
    dst_h = h
    dst_w = offs_w

    src_b = b - s0
    src_b = tl.where(src_b < 0, src_b + B, src_b)
    src_b = tl.where(src_b >= B, src_b - B, src_b)

    src_h = h + s1
    src_h = tl.where(src_h < 0, src_h + H, src_h)
    src_h = tl.where(src_h >= H, src_h - H, src_h)

    src_w = offs_w + s2
    src_w = src_w % W

    src = src_b * (H * W) + src_h * W + src_w
    x = tl.load(x_ptr + src)
    dst = dst_b * (H * W) + dst_h * W + dst_w
    tl.store(y_ptr + dst, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        if torch.is_tensor(shift):
            s = shift.detach().to(dtype=torch.int64).reshape(-1)
            self.s0 = int(s[0].item())
            self.s1 = int(s[1].item()) if s.numel() >= 2 else 0
            self.s2 = int(s[2].item()) if s.numel() >= 3 else 0
        elif isinstance(shift, (list, tuple)):
            self.s0 = int(shift[0])
            self.s1 = int(shift[1]) if len(shift) >= 2 else 0
            self.s2 = int(shift[2]) if len(shift) >= 3 else 0
        else:
            self.s0 = int(shift)
            self.s1 = 0
            self.s2 = 0

    def forward(self, x):
        B, H, W = x.shape
        y = torch.empty_like(x)
        _roll_kernel[(B * H,)](x, y, B, H, W, self.s0, self.s1, self.s2, SW=W)
        return y
