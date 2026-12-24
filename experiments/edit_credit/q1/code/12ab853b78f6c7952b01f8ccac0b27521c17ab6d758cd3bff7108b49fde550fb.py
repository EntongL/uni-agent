import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(X, Out, HALF, OUT_NUMEL):
    # X shape (C,H,W,2*HALF), Out shape (C,H,W,HALF).
    # One output element per thread: flat index i.
    # row = i // HALF ; x1 = X[i] ; x2 = X[i + HALF*row] ; out = x1*x2
    i = tl.program_id(0)
    row = i // HALF
    x1 = tl.load(X + i)
    x2 = tl.load(X + i + HALF * row)
    tl.store(Out + i, x1 * x2)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        C, H, W, D = x.shape
        HALF = D // 2
        out = torch.empty((C, H, W, HALF), dtype=x.dtype, device=x.device)
        OUT_NUMEL = C * H * W * HALF
        grid = (OUT_NUMEL,)
        _relu6_glu_kernel[grid](x, out, HALF, OUT_NUMEL)
        return out
