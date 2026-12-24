import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, B, H, W, shift0, shift1, BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)
    i = pid_bh // H
    j = pid_bh % H

    # torch.roll: out[i,j,k] = x[(i-shift0)%B, (j-shift1)%H, k]
    # add size before mod to keep operands non-negative (NPU % of negative is unsafe)
    si = (i - shift0 + B) % B
    sj = (j - shift1 + H) % H

    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs_w < W

    src_ptr = X + (si * H + sj) * W + offs_w
    x = tl.load(src_ptr, mask=mask)
    dst_ptr = Y + (i * H + j) * W + offs_w
    tl.store(dst_ptr, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift0 = int(shift[0])
        self.shift1 = int(shift[1])

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        y = torch.empty_like(x)
        BLOCK_W = 256
        grid = (B * H, triton.cdiv(W, BLOCK_W))
        _roll_kernel[grid](x, y, B, H, W, self.shift0, self.shift1, BLOCK_W=BLOCK_W)
        return y
