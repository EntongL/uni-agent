import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     B, C, H, W,
                     CWH, CW,
                     BLOCK_W: tl.constexpr,
                     BLOCK_C: tl.constexpr):
    pid0 = tl.program_id(0)  # batch b
    pid1 = tl.program_id(1)  # w-block index

    w0 = pid1 * BLOCK_W
    base = x_ptr + pid0 * CWH
    w = tl.arange(0, BLOCK_W)
    c = tl.arange(0, BLOCK_C)

    # 2D tile [c, w]; for a fixed (b, w) column the C values are contiguous (stride 1).
    # Reduce max over C then H, then log2.
    maxv = tl.full((BLOCK_C, BLOCK_W), float('-inf'), tl.float32)
    for h in tl.range(H):
        # offset = h*CW + c*W + w  (contiguous along c within a fixed w)
        offs = base + h * CW + c[:, None] * W + (w0 + w)[None, :]
        v = tl.load(offs)
        maxv = tl.maximum(maxv, v)

    res = tl.math.log2(tl.max(maxv, 0))
    offs_out = out_ptr + pid0 * (H * W) + w0 + w
    tl.store(offs_out, res)


def _max_log2(x, BLOCK_W, BLOCK_C):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    CWH = C * H * W
    CW = C * W
    grid = (B, triton.cdiv(W, BLOCK_W))
    _max_log2_kernel[grid](x, out, B, C, H, W, CWH, CW,
                           BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        # BLOCK_C=64, BLOCK_W=256 -> 2D tile 16384 elems (65536 bits) + multibuffer stays under UB.
        return _max_log2(x, BLOCK_W=256, BLOCK_C=64)
