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
    C, BH, BW,
    POH: tl.constexpr,
    POW: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    m = tl.program_id(2)

    p = tl.arange(0, POH)
    q = tl.arange(0, POW)
    m0 = p * BH + tl.arange(0, BH)
    n0 = q * BW + tl.arange(0, BW)

    # gidx[i, j] = indices[b, c, m, i, j]
    idx_off = ib * b + ic * c + im * m + iw * (m0[:, None] + n0[None, :])
    gidx = tl.load(idx_ptr + idx_off)  # (BH, BW)

    # x[b, c, m, i, j]
    x_off = xb * b + xc * c + xh * m + xw * gidx
    vals = tl.load(x_ptr + x_off)  # (BH, BW)

    # AdaptiveAvgPool2d output shape: (ceil(H/POH), ceil(W/POW));
    # the reference divides by the full window size BH*BW.
    s = tl.sum(vals, 1)  # (BH,)
    s = tl.sum(s, 0)     # scalar
    res = s / (BH * BW)

    tl.store(out_ptr + ob * b + oc * c + om * m + p, res)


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

        BH = H // POH
        BW = W // POW

        xs = x.stride()
        is_ = indices.stride()
        os_ = out.stride()

        grid = (B, C, POH)
        _gather_pool_kernel[grid](
            x, indices, out,
            xs[0], xs[1], xs[2], xs[3],
            is_[0], is_[1], is_[2], is_[3],
            os_[0], os_[1], os_[2], os_[3],
            C, BH, BW,
            POH, POW,
        )
        return out
