import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    h_off = tl.arange(0, BLOCK_H)
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    base = X + pid_b * H * W
    ptrs = base + h_off[:, None] * W + w_off[None, :]

    x = tl.load(ptrs)
    x = x.to(tl.float32)

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    sm = e / s

    out = sm / (1.0 + tl.exp(-sm))

    out = out.to(Y.dtype.element_ty)
    tl.store(ptrs, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_W = min(triton.next_power_of_2(W), 32)
        BLOCK_H = min(triton.next_power_of_2(H), 32)
        grid = (B, W // BLOCK_W)
        _softmax_sigmoid_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
