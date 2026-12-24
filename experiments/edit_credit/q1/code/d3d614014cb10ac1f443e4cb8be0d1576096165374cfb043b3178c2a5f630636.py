import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     C, H, W,
                     CWH, CW,
                     BLOCK_C: tl.constexpr):
    b = tl.program_id(0)   # batch index
    w = tl.program_id(1)   # output column

    # x[b, c, h, w] contiguous: for fixed (b, h, w) the C slice has stride 1.
    # Reduce max over C (dim=1) and H, then log2. Each program handles one (b, w)
    # and loops over H, keeping the live UB tile at just BLOCK_C floats (1D contiguous
    # load, no 2D reduction, no gather) -> stays within the platform UB limit.
    base = x_ptr + b * CWH
    c = tl.arange(0, BLOCK_C)

    maxv = tl.load(base + 0 * CW + w + c)   # h = 0
    for h in range(1, H):
        v = tl.load(base + h * CW + w + c)
        maxv = tl.maximum(maxv, v)

    res = tl.math.log2(tl.max(maxv, 0))     # scalar
    tl.store(out_ptr + b * (H * W) + w, res)


def _max_log2(x, BLOCK_C):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    CWH = C * H * W
    CW = C * W
    grid = (B, W)
    _max_log2_kernel[grid](x, out, C, H, W, CWH, CW, BLOCK_C=BLOCK_C)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x, BLOCK_C=128)
