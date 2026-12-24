import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean1_scalar_tile_kernel(
    x_ptr, s_ptr, out_ptr,
    H, W, K,
    TILE: tl.constexpr,
):
    b = tl.program_id(0)
    i0 = tl.program_id(1)
    j0 = tl.program_id(2)

    off_k = tl.arange(0, K)
    ii = tl.arange(0, TILE)
    jj = tl.arange(0, TILE)

    base = x_ptr + (b * K * H * W)
    rmask = ii[:, None] < H
    cmask = jj[None, :] < W
    mask2d = rmask & cmask

    acc = tl.zeros((TILE, TILE), dtype=x_ptr.dtype.element_ty)
    for f in tl.static_range(K):
        p = base + (f * H * W) + (ii[:, None] * W + jj[None, :])
        v = tl.load(p, mask=mask2d, other=0.0)
        acc += v

    acc = acc / K
    s = tl.load(s_ptr)
    acc = acc * s

    out_row0 = (b * H + i0) * W + j0
    outp = out_ptr + out_row0 + (ii[:, None] * W + jj[None, :])
    tl.store(outp, acc, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        B, K, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)

        TILE = 32
        Ht = triton.cdiv(H, TILE)
        Wt = triton.cdiv(W, TILE)
        grid = (B, Ht, Wt)
        _mean1_scalar_tile_kernel[grid](
            x, self.scalar_tensor, out,
            H, W, K,
            TILE=TILE,
        )
        return out
