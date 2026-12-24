import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr,
                 B, H, W, s0, s1,
                 HW,
                 BLOCK_SIZE: tl.constexpr):
    # Per-element roll:  out[b, h, w] = x[(b - s0) % B, (h - s1) % H, w]
    # with s0 = -shift[0] (i.e. b - s0 = b + shift[0]) and s1 = shift[1]
    # (i.e. h - s1 = h - shift[1]).  Every output element reads exactly one
    # distinct source element (no gather / re-reads), so the result is
    # bit-identical to the reference roll.  Element offsets stay under
    # B*H*W (small), so 32-bit index math is safe.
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
        # KernelGYM passes get_inputs() = [x] (a list) to model(*inputs), so x
        # arrives as a one-element list.  The documented get_inputs() returns a
        # list, so accept either form and use the first tensor.
        if isinstance(x, (list, tuple)):
            x = x[0]

        x = x.contiguous()
        out = torch.empty_like(x)
        B, H, W = x.shape
        s0 = -self.shift[0]   # b - s0 == b + shift[0]
        s1 = self.shift[1]    # h - s1 == h - shift[1]
        HW = H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(B * H * W, BLOCK_SIZE),)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, HW,
                           BLOCK_SIZE=BLOCK_SIZE)
        return out
