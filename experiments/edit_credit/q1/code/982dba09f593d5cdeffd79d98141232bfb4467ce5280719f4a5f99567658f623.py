import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(
    x_ptr, out_ptr,
    M, K, H, W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    hi = tl.program_id(1)
    wi = tl.program_id(2)

    h0 = hi * BLOCK_H
    w0 = wi * BLOCK_W

    rh = tl.arange(0, BLOCK_H)
    rw = tl.arange(0, BLOCK_W)
    mask2d = ((h0 + rh) < H)[:, None] & ((w0 + rw) < W)[None, :]

    acc = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=x_ptr.dtype.element_ty)

    for k in range(0, K):
        base = x_ptr + (m * K + k) * H * W
        ptrs = base + (h0 + rh)[:, None] * W + (w0 + rw)[None, :]
        loaded = tl.load(ptrs, mask=mask2d, other=float('-inf'))
        acc = tl.maximum(acc, loaded)

    res = tl.log2(acc)
    out_base = out_ptr + (m * H + h0 + rh)[:, None] * W + (w0 + rw)[None, :]
    tl.store(out_base, res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, K, H, W = x.shape
        out = torch.empty((M, 1, H, W), dtype=x.dtype, device=x.device)
        BLOCK_H = 64
        BLOCK_W = 64
        grid = (M, H // BLOCK_H, W // BLOCK_W)
        _max_log2_kernel[grid](x, out, M, K, H, W,
                               BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
