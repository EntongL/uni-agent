import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_flat(X, OUT, H, W,
                   BLOCK_W: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    wt = tl.program_id(2)
    col = wt * BLOCK_W + tl.arange(0, BLOCK_W)
    # contiguous flat base of x[b, 0, h, wt*BLOCK_W]; channel n stride = H*W
    base = (b * H + h) * W + wt * BLOCK_W
    HW = H * W
    acc = tl.full((BLOCK_W,), float('-inf'), dtype=X.dtype.element_ty)
    for n in tl.range(0, 128):
        v = tl.load(X + base + n * HW)
        acc = tl.maximum(acc, v)
    out = tl.log2(acc)
    obase = (b * H + h) * W + wt * BLOCK_W
    tl.store(OUT + obase + col, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, N, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        BW = 128
        nw = W // BW
        _max_log2_flat[(B, H, nw)](x, out, H, W, BLOCK_W=BW)
        return out
