import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sigmoid_kernel(X, Y, H, W, BLOCK_H: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    h_off = tl.arange(0, BLOCK_H)
    # one program handles a single (batch, width-column); reduce over height (dim=1)
    base = X + pid_b * H * W + pid_w
    ptrs = base + h_off * W

    x = tl.load(ptrs)              # [BLOCK_H]  = x[b, h, w]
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
        BLOCK_H = min(triton.next_power_of_2(H), 32)
        grid = (B, W)
        _softmax_sigmoid_kernel[grid](x, out, H, W, BLOCK_H=BLOCK_H)
        return out
