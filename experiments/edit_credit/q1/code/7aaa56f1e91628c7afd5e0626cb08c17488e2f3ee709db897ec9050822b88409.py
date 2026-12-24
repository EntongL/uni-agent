import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_grid(X, OUT, B, N, H, W,
                   x_stride_b, x_stride_n, x_stride_h,
                   o_stride_b, o_stride_h,
                   BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one output row r = b*H + h, W columns in one tile
    r = pid
    b = r // H
    h = r % H
    col = tl.arange(0, BLOCK_W)
    wmask = col < W
    base = b * x_stride_b + h * x_stride_h
    acc = tl.full((BLOCK_W,), float('-inf'), dtype=X.dtype.element_ty)
    for n in tl.range(0, N):
        vals = tl.load(X + base + n * x_stride_n + col, mask=wmask)
        acc = tl.maximum(acc, vals)
    out = tl.log2(acc)
    obase = b * o_stride_b + h * o_stride_h
    tl.store(OUT + obase + col, out, mask=wmask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        sx = x.stride()
        so = out.stride()
        BW = 256
        _max_log2_grid[(B * H,)](x, out, B, N, H, W,
                                 sx[0], sx[1], sx[2],
                                 so[0], so[2],
                                 BLOCK_W=BW)
        return out
