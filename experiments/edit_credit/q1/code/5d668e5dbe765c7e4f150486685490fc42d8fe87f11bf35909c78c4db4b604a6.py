import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 B, H, W, s0, s1,
                 HW,
                 BLOCK_SIZE: tl.constexpr):
    # Exact Triton implementation of torch.roll(x, shifts=(s0, s1), dims=(0, 1)):
    #   out[b, h, w] = x[(b - s0) % B, (h - s1) % H, w]
    # Each output element reads its own source element (no gather, no re-reads),
    # so the result is bit-identical to torch.roll.  Integer element offsets are
    # at most B*H*W (small), so 32-bit index math is safe here.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (B * H * W)

    b = offs // HW
    rem = offs - b * HW
    h = rem // W
    w = rem - h * W

    sb = (b - s0) % B
    sh = (h - s1) % H

    src = sb * HW + sh * W + w
    tl.store(out_ptr + offs, tl.load(x_ptr + src, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = tuple(int(s) for s in shift)

    def forward(self, x):
        # reference.py's Model.forward(x) takes the raw input tensor directly
        # (self.identity(x); torch.roll(x, ...)).  Mirror that contract exactly:
        # x is the 3-D tensor, never a list.
        x = x.contiguous()
        out = torch.empty_like(x)
        B, H, W = x.shape
        s0 = self.shift[0]
        s1 = self.shift[1]
        HW = H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(B * H * W, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, HW,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
