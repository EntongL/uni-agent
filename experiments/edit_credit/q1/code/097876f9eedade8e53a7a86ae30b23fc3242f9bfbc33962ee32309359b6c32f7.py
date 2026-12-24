import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, y_ptr, B, H, W, s0, s1, s2):
    pid = tl.program_id(0)
    offs = tl.arange(0, 256)
    offs += pid * 256
    mask = offs < (B * H * W)

    b = offs // (H * W)
    r = offs % (H * W)
    h = r // W
    w = r % W

    sb = (b - s0) % B
    sh = (h + s1) % H
    sw = (w + s2) % W

    src = sb * (H * W) + sh * W + sw
    x = tl.load(x_ptr + src, mask=mask)
    tl.store(y_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        if isinstance(shift, (list, tuple)):
            self.s0 = int(shift[0])
            self.s1 = int(shift[1]) if len(shift) >= 2 else 0
            self.s2 = int(shift[2]) if len(shift) >= 3 else 0
        elif torch.is_tensor(shift):
            self.s0 = 0
            self.s1 = 0
            self.s2 = 0
        else:
            self.s0 = int(shift)
            self.s1 = 0
            self.s2 = 0

    def forward(self, x):
        B, H, W = x.shape
        y = torch.empty_like(x)
        n = B * H * W
        grid = (triton.cdiv(n, 256),)
        _roll_kernel[grid](x, y, B, H, W, self.s0, self.s1, self.s2)
        return y
