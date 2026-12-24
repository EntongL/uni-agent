import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BLOCK_H: tl.constexpr):
    # x has shape [B, H, W]; reduce over dim=1 (height).
    # Each program handles one (batch, width-column) and reduces over height.
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    h_off = tl.arange(0, BLOCK_H)
    mask = h_off < H

    # pointer for out[b, h, w] == b*H*W + h*W + w
    base = pid_b * H * W + pid_w
    x_ptrs = X + base + h_off * W
    y_ptrs = Y + base + h_off * W

    x = tl.load(x_ptrs, mask=mask, other=float('-inf')).to(tl.float32)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s

    out = sm / (1.0 + tl.exp(-sm))

    out = out.to(Y.dtype.element_ty)
    tl.store(y_ptrs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = min(triton.next_power_of_2(H), 32)
        grid = (B, W)
        _softmax_sigmoid_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
