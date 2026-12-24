import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, HALF, NROWS, BLOCK: tl.constexpr):
    # X shape (C,H,W,2*HALF), Out shape (C,H,W,HALF).
    # Program pid (0..NROWS-1) is the row index. j indexes the half.
    #   x1 = X[pid*2*HALF + j]         (first contiguous half)
    #   x2 = X[pid*2*HALF + HALF + j]  (second contiguous half)
    #   out[pid*HALF + j] = relu6(x1) * relu6(x2)
    start = tl.program_id(0)
    step = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for pid in range(start, NROWS, step):
        xb = pid * (2 * HALF)
        x1 = tl.load(X + xb + offs)
        x2 = tl.load(X + xb + HALF + offs)
        r1 = tl.minimum(tl.maximum(x1, 0.0), 6.0)
        r2 = tl.minimum(tl.maximum(x2, 0.0), 6.0)
        tl.store(Out + pid * HALF + offs, r1 * r2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        C, H, W, D = x.shape
        HALF = D // 2
        NROWS = C * H * W
        out = torch.empty((C, H, W, HALF), dtype=x.dtype, device=x.device)
        grid = (256,)
        _relu6_glu_kernel[grid](x, out, HALF, NROWS, BLOCK=HALF)
        return out
