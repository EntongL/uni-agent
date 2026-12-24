import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(X, Out, B, H, W,
                       s0, s1, cond,
                       NUM_PROGRAMS: tl.constexpr,
                       BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    total = B * H * W
    HW = H * W

    base = pid * BLOCK_SIZE
    for _ in range(0, (total + NUM_PROGRAMS * BLOCK_SIZE - 1) // (NUM_PROGRAMS * BLOCK_SIZE)):
        offs = base + tl.arange(0, BLOCK_SIZE)
        mask = offs < total

        # out[o0,o1,o2] = clamp( x[(o0-s0)%B, (o1-s1)%H, o2] )
        # Add B / H before the modulo so the operand is non-negative:
        # Triton's signed-integer % can truncate toward zero, unlike torch's
        # floored modulo used by torch.roll.
        ob = offs // HW
        rem = offs % HW
        oh = rem // W
        ow = rem % W

        sb = (ob - s0 + B) % B
        sh = (oh - s1 + H) % H
        sw = ow

        src = sb * HW + sh * W + sw

        xv = tl.load(X + src, mask=mask)
        yv = tl.where(xv > cond, xv, cond)
        tl.store(Out + offs, yv, mask=mask)

        base += NUM_PROGRAMS * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        s0, s1 = self.shift
        cond = self.condition_tensor.item()

        out = torch.empty_like(x)
        total = B * H * W
        NUM_PROGRAMS = 256
        BLOCK_SIZE = 1024
        _where_roll_kernel[(NUM_PROGRAMS,)](
            x, out, B, H, W, s0, s1, cond,
            NUM_PROGRAMS=NUM_PROGRAMS, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
