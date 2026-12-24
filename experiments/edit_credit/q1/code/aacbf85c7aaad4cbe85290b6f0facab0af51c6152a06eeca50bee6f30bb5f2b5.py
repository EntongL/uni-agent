import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     CWH, CW,
                     WCHUNK: tl.constexpr,
                     NW: tl.constexpr,
                     BLOCK_CW: tl.constexpr):
    # Grid (B, H, W // WCHUNK).
    # For a fixed (b, h, w-chunk) the C*W slice of x[b, :, h, :] is contiguous
    # (stride 1). Load it as ONE flat contiguous 1D tile (BLOCK_CW = C*W), reduce
    # to a scalar max, log2, then broadcast to the W-chunk of the output.
    # Only a single 1D contiguous load + 1D reduce + 1D contiguous store => minimal UB
    # (no 2D reduction, no gather, no multi-buffer growth).
    b = tl.program_id(0)
    h = tl.program_id(1)
    wt = tl.program_id(2)

    base = x_ptr + b * CWH + h * CW
    cw = tl.arange(0, BLOCK_CW)
    v = tl.load(base + cw)            # flat contiguous [C*W]
    m = tl.max(v)                     # scalar = max over all C for this (b,h)
    r = tl.math.log2(m)

    w = wt * WCHUNK + tl.arange(0, WCHUNK)
    offs_out = out_ptr + b * (H * W) + h * W + w
    tl.store(offs_out, tl.full((WCHUNK,), r, tl.float32))


def _max_log2(x):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    CWH = C * H * W
    CW = C * W
    WCHUNK = 128
    grid = (B, H, W // WCHUNK)
    _max_log2_kernel[grid](x, out, B, C, H, W, CWH, CW,
                           WCHUNK=WCHUNK, NW=W // WCHUNK, BLOCK_CW=C * W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
