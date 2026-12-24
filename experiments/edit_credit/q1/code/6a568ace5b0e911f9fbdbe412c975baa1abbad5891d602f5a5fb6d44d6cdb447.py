import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_2d(X, OUT, B, N, H, W,
                 sx0, sx1, sx2,
                 so0, so2,
                 BLOCK_N: tl.constexpr, BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    wt = tl.program_id(2)
    col = wt * BLOCK_W + tl.arange(0, BLOCK_W)
    wmask = col < W
    n = tl.arange(0, BLOCK_N)
    offs = (b * sx0 + h * sx2) + n[:, None] * sx1 + col[None, :]
    tile = tl.load(X + offs, mask=(n[:, None] < N) & (wmask[None, :]),
                   other=float('-inf'))
    m = tl.max(tile, axis=0)
    out = tl.log2(m)
    obase = b * so0 + h * so2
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
        BN = _next_pow2(N)
        BW = 256
        nw = _next_pow2(W) // BW
        _max_log2_2d[(B, H, nw)](x, out, B, N, H, W,
                                 sx[0], sx[1], sx[2],
                                 so[0], so[2],
                                 BLOCK_N=BN, BLOCK_W=BW)
        return out
