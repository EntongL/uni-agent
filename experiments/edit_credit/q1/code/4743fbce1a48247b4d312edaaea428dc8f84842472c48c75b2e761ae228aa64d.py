import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_abs_hw_kernel(X, Y,
                        NC, H, W,
                        flip_h: tl.constexpr, flip_w: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr):
    """Tensor viewed as [NC, H, W]: leading dims folded into NC, last two dims
    spatial. out[idx] = abs(in[src(idx)]) where within each NC slab the spatial
    coords (h,w) are (optionally) flipped. idx enumerates flattened [NC,H,W]."""
    blk = tl.program_id(0)
    idx = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    HW = H * W
    total = NC * HW
    mask = idx < total

    nc = idx // HW
    sr_in_slab = idx - nc * HW          # == h*W + w in-slab offset
    w = sr_in_slab % W
    h = sr_in_slab // W

    src_h = (H - 1 - h) if flip_h else h
    src_w = (W - 1 - w) if flip_w else w
    src_flat = nc * HW + src_h * W + src_w

    val = tl.load(X + src_flat, mask=mask)
    tl.store(Y + idx, tl.abs(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flip_dims):
        super().__init__()
        self.flip_dims = tuple(int(d) for d in flip_dims)

    def forward(self, x):
        fd_set = set(self.flip_dims)
        xs = x.contiguous()
        nd = xs.dim()
        Hs = xs.size(-2)
        Ws = xs.size(-1)
        HW = Hs * Ws
        # NC = product of all leading dims before the last two spatial dims,
        # obtained without a host loop.
        NC = xs.numel() // HW
        flip_last2 = ((nd - 2) in fd_set) and (Hs > 1)
        flip_last1 = ((nd - 1) in fd_set) and (Ws > 1)
        y = torch.empty_like(xs)
        total = NC * HW
        BLOCK_SIZE = 512
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _flip_abs_hw_kernel[grid](xs, y, NC, Hs, Ws,
                                  flip_last2, flip_last1,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return y
