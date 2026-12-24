import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, H, W, HALF, OUT_NUMEL, BLOCK: tl.constexpr):
    # X shape (C,H,W,2*HALF), Out shape (C,H,W,HALF).
    # Output flat index i -> c,h,w (row-major strides, no division) and
    # j = row - i (subtraction, no division).
    #   x1 = X[((c*H + h)*W + w)*2*HALF + j]
    #   x2 = X[((c*H + h)*W + w)*2*HALF + HALF + j]
    #   out[i] = relu6(x1) * x2
    start = tl.program_id(0)
    step = tl.num_programs(0)
    base = start * BLOCK
    offs = tl.arange(0, BLOCK)
    for it in range(0, (OUT_NUMEL - base) // BLOCK):
        i = base + offs
        c = i // (H * W * HALF)
        rem = i - c * (H * W * HALF)
        h = rem // (W * HALF)
        rem2 = rem - h * (W * HALF)
        w = rem2 // HALF
        row = i - w * HALF
        j = row - i
        rowb = ((c * H + h) * W + w) * (2 * HALF)
        x1 = tl.load(X + rowb + j)
        x2 = tl.load(X + rowb + HALF + j)
        r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
        tl.store(Out + i, r1 * x2)
        base += step * BLOCK


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        C, H, W, D = x.shape
        HALF = D // 2
        out = torch.empty((C, H, W, HALF), dtype=x.dtype, device=x.device)
        OUT_NUMEL = C * H * W * HALF
        BLOCK = 64
        grid = (256,)
        _relu6_glu_kernel[grid](x, out, H, W, HALF, OUT_NUMEL, BLOCK=BLOCK)
        return out
