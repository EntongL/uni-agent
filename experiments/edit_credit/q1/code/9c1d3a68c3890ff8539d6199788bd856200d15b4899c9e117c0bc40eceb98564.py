import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     CWH, CW,
                     BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)  # batch b
    pid1 = tl.program_id(1)  # output column w0

    base = x_ptr + pid0 * CWH
    c = tl.arange(0, BLOCK_C)

    # For each output column w0, x[b, c, h, w0] is contiguous over c (stride 1).
    # Load the C-slice for every h, take the elementwise max across h, then max over c.
    maxv = tl.load(base + 0 * CW + w0 + c)  # start with h=0
    for h in tl.range(1, H):
        v = tl.load(base + h * CW + w0 + c)
        maxv = tl.maximum(maxv, v)

    res = tl.math.log2(tl.max(maxv, 0))
    tl.store(out_ptr + pid0 * (H * W) + w0, res)


def _max_log2(x, BLOCK_C):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    CWH = C * H * W
    CW = C * W
    grid = (B, W)
    _max_log2_kernel[grid](x, out, B, C, H, W, CWH, CW,
                           BLOCK_C=BLOCK_C)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x, BLOCK_C=128)
