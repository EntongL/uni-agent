import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    xb, xc, xh, xw,
    ib, ic, im, iw,
    ob, oc, om, on,
    C, H, W,
    POH: tl.constexpr,
    POW: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    op = tl.program_id(2)
    oq = tl.program_id(3)

    BH = H // POH
    BW = W // POW

    m0 = op * BH
    n0 = oq * BW

    # fixed power-of-two tiles that cover the whole (BH x BW) window
    BM: tl.constexpr = 8
    BN: tl.constexpr = 8

    # per-element gather over the window, masked to the actual window size
    i = tl.arange(0, BM)
    j = tl.arange(0, BN)
    mask = (i[:, None] < BH) & (j[None, :] < BW)

    gidx = tl.load(
        idx_ptr + ib * b + ic * c + im * (m0 + i[:, None]) + iw * (n0 + j[None, :]),
        mask=mask,
        other=0,
    )
    val = tl.load(
        x_ptr + xb * b + xc * c + xh * (m0 + i[:, None]) + xw * gidx,
        mask=mask,
        other=0.0,
    )

    # AdaptiveAvgPool2d divides by the full window size BH*BW
    s = tl.sum(val, 0)
    out_val = tl.sum(s) / (BH * BW)

    tl.store(out_ptr + ob * b + oc * c + om * op + on * oq, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = tuple(pool_output_size)

    def forward(self, x, indices):
        B, C, H, W = x.shape
        POH, POW = self.pool_output_size

        out = torch.empty((B, C, POH, POW), device=x.device, dtype=x.dtype)

        xs = x.stride()
        is_ = indices.stride()
        os_ = out.stride()

        grid = (B, C, POH, POW)
        _gather_pool_kernel[grid](
            x, indices, out,
            xs[0], xs[1], xs[2], xs[3],
            is_[0], is_[1], is_[2], is_[3],
            os_[0], os_[1], os_[2], os_[3],
            C, H, W,
            POH, POW,
        )
        return out
