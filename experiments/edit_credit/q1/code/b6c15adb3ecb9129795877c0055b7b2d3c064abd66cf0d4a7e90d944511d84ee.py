import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, B, C, H, W,
                     BLOCK_W: tl.constexpr):
    # Reference: torch.max(x, dim=1, keepdim=True) then torch.log2 on x=[B,C,H,W].
    # torch.max keeps the reduced dim (dim=1 = C) as 1 -> output [B,1,H,W].
    # So reduce over C only, preserving H,W: out[b,0,h,w] = log2(max_c x[b,c,h,w]).
    # x[b, c, h, w] is contiguous over (c, w): element (c,w) at row offset c*W + w.
    # For fixed (b, h, w), the C slice spans C*W contiguous floats -> loop tiles.
    b = tl.program_id(0)
    h = tl.program_id(1)
    wt = tl.program_id(2)
    w = wt * BLOCK_W + tl.arange(0, BLOCK_W)
    # base of x[b, :, h, w]; tile over the C*W contiguous block
    base = x_ptr + b * (C * H * W) + h * W + w
    m = tl.full((BLOCK_W,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for i in tl.range(0, C * W, BLOCK_W):
        v = tl.load(base + i)
        m = tl.maximum(m, v)
    r = tl.max(m, 0)
    tl.store(out_ptr + (b * H + h) * W + w, tl.math.log2(r))


def _max_log2(x, BLOCK_W=1024):
    B, C, H, W = x.shape
    out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
    grid = (B, H, W // BLOCK_W)
    _max_log2_kernel[grid](x, out, B, C, H, W, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
