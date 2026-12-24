import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(X, Y, B, C, H, W, s1, s2,
                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)
    mask = (h[:, None] < H) & (w[None, :] < W)

    # destination (b, c, h, w) <- source (b, c-s1, h-s2, w)
    c = pid_bc % C
    b = pid_bc // C
    src_c = (c - s1) % C
    src_h = (h - s2) % H

    src_h = tl.where(mask, src_h, 0)
    src_c = tl.where(mask, src_c, 0)

    offs = b * C * H * W + src_c * H * W + src_h[:, None] * W + w[None, :]
    x = tl.load(X + offs, mask=mask)
    y = tl.sin(x)
    tl.store(Y + offs, y, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        shift_amount = self.shift_amount
        B, C, H, W = x.shape
        x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK_H = _next_pow2(H)
        BLOCK_W = _next_pow2(W)
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B * C)
        _roll_sin_kernel[grid](
            x, y, B, C, H, W,
            int(shift_amount[0]), int(shift_amount[1]),
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return y
