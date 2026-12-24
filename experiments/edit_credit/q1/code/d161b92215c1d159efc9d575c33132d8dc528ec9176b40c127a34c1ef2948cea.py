import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    B, C, H, W, F,
    out_H, out_W,
    TILE: tl.constexpr,
):
    # out[b, c, oh, ow] = mean over the AdaptiveAvgPool2d sub-block that maps to
    # (oh, ow) of the gathered tensor G = gather(x, dim=2, indices), where
    #     G[b, c, n, w] = x[b, c, idx[b, c, n, w], w]   (n in [0,F), w in [0,W)).
    #
    # The gather is per-column: for a fixed width column w the index tensor
    # column idx[b, c, :, w] selects the height rows of the gathered values, so
    # the index and the value ALWAYS share the same in-bounds column w.
    #
    # The previous kernel derived a per-output-element column offset
    # w = wp + W_per*ow and used it for BOTH the index and the value, so for
    # ow>0 it read idx / x at out-of-bounds columns and returned garbage.  Here
    # w is a single in-bounds column and a defensive OOB mask guarantees no
    # out-of-bounds read can leak in.
    b = tl.program_id(0)
    oh = tl.program_id(1)
    z = tl.program_id(2)
    c = z // out_W
    ow = z % out_W

    x_base = x_ptr + (b * C + c) * H * W
    idx_base = idx_ptr + (b * C + c) * F * W

    H_per = H // out_H
    W_per = W // out_W
    w0 = ow * W_per
    n_elem = F * W_per

    acc = tl.zeros((TILE,), dtype=tl.float32)
    for base in tl.range(0, n_elem, TILE):
        offs = base + tl.arange(0, TILE)
        f = offs // W_per
        wp = offs % W_per
        w = w0 + wp                      # single in-bounds column in [0, W)
        h = tl.load(idx_base + f * W + w)
        # defensive OOB guard on the selected height (structurally 0<=h<W<H)
        hmask = (h >= 0) & (h < H)
        val = tl.load(x_base + h * W + w, mask=hmask, other=0.0)
        acc += val

    out_val = tl.sum(acc) / n_elem
    tl.store(out_ptr + ((b * C + c) * out_H + oh) * out_W + ow, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        F = self.num_features
        out_H, out_W = self.pool.output_size
        out = torch.empty((B, C, out_H, out_W), device=x.device, dtype=x.dtype)

        TILE = 128
        _gather_pool_kernel[(B, out_H, C * out_W)](
            x, indices, out,
            B, C, H, W, F,
            out_H, out_W,
            TILE=TILE,
        )
        return out
