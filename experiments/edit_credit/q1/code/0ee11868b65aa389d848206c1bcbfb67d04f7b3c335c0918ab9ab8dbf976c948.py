import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, C, H, W, HALF, OUT_NUMEL, BLOCK: tl.constexpr):
    # X shape (C,H,W,2*HALF), Out shape (C,H,W,HALF).
    # Flat index i in [0, OUT_NUMEL):
    #   c = i // (H*W*HALF); r = i % (H*W*HALF); hw = r // HALF; h = hw // W; w = hw % W
    #   X1 = ((c*H + h)*W + w)*2*HALF + h*HALF + i
    #   X2 = X1 + HALF
    start = tl.program_id(0)
    step = tl.num_programs(0)
    base = start * BLOCK
    offs = tl.arange(0, BLOCK)
    for it in range(0, (OUT_NUMEL - base) // BLOCK):
        i = base + offs
        c = i // (H * W * HALF)
        r = i % (H * W * HALF)
        hw = r // HALF
        h = hw // W
        w = hw % W
        x1 = tl.load(X + ((c * H + h) * W + w) * 2 * HALF + h * HALF + i)
        x2 = tl.load(X + ((c * H + h) * W + w) * 2 * HALF + h * HALF + i + HALF)
        r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
        r2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)
        tl.store(Out + i, r1 * r2)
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
        _relu6_glu_kernel[grid](x, out, C, H, W, HALF, OUT_NUMEL, BLOCK=BLOCK)
        return out
