import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_tanh_kernel(X, OUT, H, W, BLOCK_SIZE: tl.constexpr):
    # each program handles one (b*c, h) row of W elements
    bc = tl.program_id(0) // H
    h = tl.program_id(0) % H
    w = tl.arange(0, BLOCK_SIZE)
    mask = w < W
    # torch.roll(x, shifts=(1,2), dims=(2,3)): out[i] = x[(i - shift) % n]
    src_h = (h + 1) % H
    src_w = (w + 2) % W
    xptr = X + (bc * H + src_h) * W + src_w
    x = tl.load(xptr, mask=mask)
    e = tl.exp(-2.0 * x)
    y = (1.0 - e) / (1.0 + e)
    optr = OUT + (bc * H + h) * W + w
    tl.store(optr, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        _roll_tanh_kernel[(B * C * H,)](
            x, out, H, W, BLOCK_SIZE=triton.next_power_of_2(W)
        )
        return out
