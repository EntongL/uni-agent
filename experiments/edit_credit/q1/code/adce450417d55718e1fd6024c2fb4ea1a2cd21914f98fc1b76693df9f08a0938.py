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

    for k0 in range(0, K, BLOCK_K):
        rk = tl.arange(0, BLOCK_K)
        base = x_ptr + (m * K) * H * W
        # tile [BLOCK_K, BLOCK_H, BLOCK_W]
        ptrs = base + ((k0 + rk)[:, None, None] * H
                       + (h0 + rh)[None, :, None]) * W \
                       + (w0 + rw)[None, None, :]
        kmask = (k0 + rk) < K
        loaded = tl.load(ptrs, mask=kmask[:, None, None] & mask2d[None, :, :],
                         other=float('-inf'))
        acc = tl.maximum(acc, tl.max(loaded, 0))

    res = tl.log2(acc)
    out_base = out_ptr + (m * H + h0 + rh)[:, None] * W + (w0 + rw)[None, :]
    tl.store(out_base, res, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, K, H, W = x.shape
        out = torch.empty((M, 1, H, W), dtype=x.dtype, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        BLOCK_K = 16
        grid = (M, H // BLOCK_H, W // BLOCK_W)
        _max_log2_kernel[grid](x, out, M, K, H, W,
                               BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_K=BLOCK_K)
        return out
