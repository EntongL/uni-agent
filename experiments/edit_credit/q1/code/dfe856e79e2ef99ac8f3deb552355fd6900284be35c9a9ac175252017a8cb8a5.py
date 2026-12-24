import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_scalar_kernel(x_ptr, y_ptr, B, H, W, s0, s1, s2):
    # one output element per program; scalar div/mod (exact, no cross-lane ops)
    pid = tl.program_id(0)
    b = pid % B
    t = pid // B
    h = t % H
    w = t // H
    sb = (b - s0) % B
    sh = (h + s1) % H
    sw = (w + s2) % W
    x = tl.load(x_ptr + sb * (H * W) + sh * W + sw)
    tl.store(y_ptr + pid, x)


@triton.jit
def _roll_perdim_kernel(x_ptr, y_ptr, s0_ptr, B, H, W):
    # per-batch-plane dim0 shift, per-element tl.where; no 1D->3D broadcast
    pid = tl.program_id(0)
    offs_w = tl.arange(0, W)
    sb = pid % B
    tmp = pid // B
    sh = tmp % H
    sw = tmp // H
    s0b = tl.load(s0_ptr + sb)
    dst_b = sb
    dst_h = sh
    dst_w = sw + offs_w
    src_b = dst_b - s0b
    src_b = tl.where(src_b < 0, src_b + B, src_b)
    src_b = tl.where(src_b >= B, src_b - B, src_b)
    src = src_b * (H * W) + dst_h * W + dst_w
    x = tl.load(x_ptr + src)
    dst = dst_b * (H * W) + dst_h * W + dst_w
    tl.store(y_ptr + dst, x)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self._mode = None
        if torch.is_tensor(shift):
            s = shift.detach().to(dtype=torch.int64).reshape(-1)
            self._mode = "perdim"
            self.s0_cpu = s[:1].clone().contiguous()
        elif isinstance(shift, (list, tuple)):
            self._mode = "tuple"
            self.s0 = int(shift[0])
            self.s1 = int(shift[1]) if len(shift) >= 2 else 0
            self.s2 = int(shift[2]) if len(shift) >= 3 else 0
        else:
            self._mode = "tuple"
            self.s0 = int(shift)
            self.s1 = 0
            self.s2 = 0

    def forward(self, x):
        B, H, W = x.shape
        y = torch.empty_like(x)
        n = B * H * W
        if self._mode == "tuple":
            _roll_scalar_kernel[(n,)](x, y, B, H, W, self.s0, self.s1, self.s2)
        else:
            s0 = self.s0_cpu.to(x.device)
            _roll_perdim_kernel[(B * H,)](x, y, s0, B, H, W)
        return y
