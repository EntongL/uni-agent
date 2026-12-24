import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y, B, C, H, W, s1, s2,
                     BLOCK: tl.constexpr):
    # Direct per-element mapping:
    #   y[b,c,h,w] = sin(x[b, (c - s1) % C, (h - s2) % H, w])
    # (torch.roll shifts positive values to higher indices).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    w = offs % W
    tmp = offs // W
    h = tmp % H
    tmp = tmp // H
    c = tmp % C
    b = tmp // C

    src_c = (c - s1) % C
    src_h = (h - s2) % H

    src = ((b * C + src_c) * H + src_h) * W + w
    x = tl.load(X + src)
    y = tl.sin(x)
    tl.store(Y + offs, y)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        shift_amount = self.shift_amount
        B, C, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        n = B * C * H * W
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _roll_sin_kernel[grid](
            x, y, B, C, H, W,
            int(shift_amount[0]), int(shift_amount[1]),
            BLOCK=BLOCK,
        )
        return y
