import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, W, BLOCK_H: tl.constexpr):
    # x: [B, H, W] contiguous. Reference = F.softmax(x, dim=1) then sigmoid.
    # Reduce over dim=1 (height, the W-stride axis). One program per
    # (batch, width-column); it reduces over the H axis with stride W.
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    h_off = tl.arange(0, BLOCK_H)
    base = X + pid_b * (W * W) + pid_w          # -> x[b, 0, w]
    y_base = Y + pid_b * (W * W) + pid_w        # -> y[b, 0, w]

    x = tl.load(base + h_off * W)               # [BLOCK_H] = x[b, h, w]
    x = x.to(tl.float32)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s
    out = sm / (1.0 + tl.exp(-sm))

    tl.store(y_base + h_off * W, out.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(H)
        grid = (B, W)
        _softmax_sigmoid_kernel[grid](x, out, W, BLOCK_H=BLOCK_H)
        return out
