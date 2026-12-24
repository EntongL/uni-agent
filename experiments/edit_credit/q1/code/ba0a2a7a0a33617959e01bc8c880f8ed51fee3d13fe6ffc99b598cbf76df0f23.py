import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, HW, HALF, OUT_NUMEL, BLOCK: tl.constexpr):
    # X shape (C,H,W,2*HALF), Out shape (C,H,W,HALF).
    # Output flat index i:  row = i // HALF,  j = i % HALF
    #   input flat:  p = row * (2*HALF) + j          (x1)
    #                q = p + HALF                     (x2)
    #   output flat: i = row * HALF + j
    start = tl.program_id(0)
    step = tl.num_programs(0)
    base = start * BLOCK
    offs = tl.arange(0, BLOCK)
    for it in range(0, (OUT_NUMEL - base) // BLOCK):
        i = base + offs
        row = i // HALF
        j = i % HALF
        p = row * (2 * HALF) + j
        x1 = tl.load(X + p)
        x2 = tl.load(X + p + HALF)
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
        _relu6_glu_kernel[grid](x, out, C * H * W, HALF, OUT_NUMEL, BLOCK=BLOCK)
        return out
