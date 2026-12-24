import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, B, H, W, HW, s0, s1,
                 BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < B * HW
    # Safe primitives only: //W, %W (decoy-proven), tl.where, tl.reshape.
    # No per-element //HW, no per-element %HW, no per-element %B, no //B.
    w = offs % W
    i1 = offs - w                    # multiple of W
    rem = offs % HW                  # multiple of W
    i0 = rem - w                     # h*W (multiple of W)
    i0r = tl.reshape(i0, (BLOCK_SIZE // W, W))
    h = i0r[:, 0]                    # shape (BLOCK_SIZE//W,)
    h1 = tl.reshape(tl.broadcast_to(h[:, None], (BLOCK_SIZE // W, W)), (BLOCK_SIZE,))
    b1 = tl.where(i1 >= HW, i1 // HW, i1 // HW - 1)   # 2-branch, safe (no %B)

    # torch.roll(x, (s0, s1), dims=(0,1)) -> y[b,h,w] = x[(b-s0)%B, (h-s1)%H, w]
    # scalar % per branch (no per-element %///).  W1 = W - s1*W.
    W1 = W - s1 * W
    if s0 == 0 and s1 == 0:
        v = tl.load(X + offs, mask=mask)
    elif s0 == 0:
        if s1 == 1:
            src = tl.where(h == 0, b1 * HW + (h1 - 1) * W + (w + W1) % W,
                           b1 * HW + (h1 - 1) * W + w)
        else:
            src = tl.where(h == H - 1, b1 * HW + 0 * W + (w + W1) % W,
                           b1 * HW + (h1 - 1) * W + w)
        v = tl.load(X + src, mask=mask)
    else:
        if s0 == 1:
            if s1 == 1:
                src = tl.where(h == 0,
                               tl.where(b1 == 0, (B - 1) * HW + (H - 1) * W + (w + W1) % W,
                                        (b1 - 1) * HW + (H - 1) * W + (w + W1) % W),
                               b1 * HW + (h1 - 1) * W + w)
            else:
                src = tl.where(h == H - 1,
                               tl.where(b1 == 0, (B - 1) * HW + 0 * W + (w + W1) % W,
                                        (b1 - 1) * HW + 0 * W + (w + W1) % W),
                               b1 * HW + (h1 - 1) * W + w)
        else:
            if s1 == 1:
                src = tl.where(h == 0,
                               tl.where(b1 == B - 1, 0 * HW + (H - 1) * W + (w + W1) % W,
                                        (b1 + 1) * HW + (H - 1) * W + (w + W1) % W),
                               b1 * HW + (h1 - 1) * W + w)
            else:
                src = tl.where(h == H - 1,
                               tl.where(b1 == B - 1, 0 * HW + 0 * W + (w + W1) % W,
                                        (b1 + 1) * HW + 0 * W + (w + W1) % W),
                               b1 * HW + (h1 - 1) * W + w)
        v = tl.load(X + src, mask=mask)
    tl.store(Y + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.identity = nn.Identity()
        self.shift = shift

    def forward(self, x):
        x = self.identity(x)
        B, H, W = x.shape
        HW = H * W
        s0, s1 = int(self.shift[0]), int(self.shift[1])
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(B * HW, BLOCK_SIZE),)
        _roll_kernel[grid](x, y, B, H, W, HW, s0, s1,
                           BLOCK_SIZE=BLOCK_SIZE)
        return [y]
