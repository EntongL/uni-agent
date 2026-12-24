import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y,
                            H: tl.constexpr, W: tl.constexpr,
                            BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    base = X + (pid_b * H + pid_h) * W

    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W

    # load row of width W
    x = tl.load(base + offs_w, mask=mask_w, other=float('-inf'))

    # softmax over width W
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s

    # sigmoid
    y = tl.sigmoid(sm)

    tl.store(Y + (pid_b * H + pid_h) * W + offs_w, y, mask=mask_w)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_W = triton.next_power_of_2(W)
        grid = (B, H)
        _softmax_sigmoid_kernel[grid](x, out, H, W, BLOCK_W=BLOCK_W)
        return out
