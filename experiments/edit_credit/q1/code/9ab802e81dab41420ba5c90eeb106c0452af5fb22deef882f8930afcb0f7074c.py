import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr,
                         N, C, H, W,
                         BLK: tl.constexpr):
    c = tl.arange(0, C)[:, None]
    j = tl.arange(0, BLK)[None, :]
    pid = tl.program_id(0)
    base = pid * BLK

    off = c * H * W + base + j
    x = tl.load(x_ptr + off).to(tl.float32)
    e2 = tl.exp(2.0 * x)
    x = (e2 - 1.0) / (e2 + 1.0)

    mx = tl.max(x, 0)
    mx = tl.broadcast_to(mx, x.shape)
    e = tl.exp(x - mx)
    denom = tl.sum(e, 0)
    denom = tl.broadcast_to(denom, x.shape)
    y = e / denom
    tl.store(out_ptr + off, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        if x.dim() == 4:
            C, H, W = shape[1], shape[2], shape[3]
            B = shape[0]
        else:
            C = shape[1]
            B = 1
            H = 1
            W = shape[2]
        N = B * H * W
        out = torch.empty_like(x)
        BLK = 128
        if (W % BLK) != 0:
            BLK = 64
        if (W % BLK) != 0:
            BLK = 32
        if (W % BLK) != 0:
            BLK = 16
        grid = (W // BLK,)
        _tanh_softmax_kernel[grid](x, out, N, C, H, W, BLK=BLK)
        return out
