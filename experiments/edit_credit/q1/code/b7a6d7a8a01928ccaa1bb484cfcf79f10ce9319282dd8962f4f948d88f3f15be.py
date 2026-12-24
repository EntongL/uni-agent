import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp(x):
    try:
        return tl.exp(x)
    except Exception:
        return tl.math.exp(x)


@triton.jit
def _softmax_sigmoid_kernel(X, Y,
                            H: tl.constexpr, W: tl.constexpr,
                            BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    # X[b, h, w] contiguous: w is innermost (stride 1), h stride W, b stride H*W
    ptr = X + (pid_b * H * W) + offs_h[:, None] * W + (pid_w + offs_w[None, :])
    mask = (offs_h[:, None] < H) & (offs_w[None, :] < W)

    x = tl.load(ptr, mask=mask, other=float('-inf'))
    x = x.to(X.dtype.element_ty)

    # softmax over dim 1 = H (axis 0 of the block), in input dtype to match reference
    m = tl.max(x, axis=0)
    e = _exp(x - m[None, :])
    s = tl.sum(e, axis=0)
    sm = e / s[None, :]

    y = tl.sigmoid(sm)

    tl.store(Y + (pid_b * H * W) + offs_h[:, None] * W + (pid_w + offs_w[None, :]), y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_H = triton.next_power_of_2(H)
        BLOCK_W = triton.next_power_of_2(W)
        grid = (B, W)
        _softmax_sigmoid_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
