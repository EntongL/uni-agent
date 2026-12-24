import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr, W, BLOCK_W: tl.constexpr):
    # One program per output row: output row r holds x[r, 0:W].
    # torch.max(x, dim=1, keepdim=True) then torch.log2(x) on x=[B,C,H,W]:
    # reduce over the last dim (W, contiguous stride 1) -> max, then log2.
    r = tl.program_id(0)
    base = x_ptr + r * W
    out_base = out_ptr + r
    m = tl.full((BLOCK_W,), float("-inf"), dtype=x_ptr.dtype.element_ty)
    for off in tl.range(0, W, BLOCK_W):
        w = off + tl.arange(0, BLOCK_W)
        mask = w < W
        v = tl.load(base + w, mask=mask, other=float("-inf"))
        m = tl.maximum(m, v)
    v = tl.max(m, 0)
    tl.store(out_base, tl.math.log2(v))


def _max_log2(x, BLOCK_W=1024):
    B, C, H, W = x.shape
    out = torch.empty((B, C, H, 1), dtype=x.dtype, device=x.device)
    total = B * C * H
    _max_log2_kernel[(total,)](x, out, W, BLOCK_W=BLOCK_W)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        return _max_log2(x)
