import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    x = tl.load(X + pid * C + offs, mask=mask)
    m = tl.max(x, axis=0)
    m = tl.maximum(m, 1e-30)
    r = tl.log2(m)
    tl.store(OUT + pid * C + offs, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        BLOCK_C = 1024
        grid = (N * H * W,)
        _max_log2_kernel[grid](x, out, C, BLOCK_C=BLOCK_C)
        return out
