import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    H, W, OF,
    OH, OWd,
    stride_xb, stride_xc, stride_xh, stride_xw,
    stride_ib, stride_ic, stride_if, stride_iw,
    stride_ob, stride_oc, stride_oh, stride_ow,
):
    pid = tl.program_id(0)
    oh = pid % OH
    bcf = pid // OH
    f = bcf % OF
    bc = bcf // OF
    c = bc % 3
    b = bc // 3

    ii = tl.arange(0, 4)
    kk = tl.arange(0, 4)
    f0 = tl.arange(0, 16)

    # gather output spatial rows = indices rows (f0); spatial cols = ow0 + kk
    ii2d = ii[:, None]            # [4,1]
    f02d = f0[None, :]            # [1,16]
    kk2d = kk[None, :]            # [1,4]
    ow02d = (kk2d * (W // OWd))   # [1,4]

    # indices[(b,c,f0, ow0+kk)] -> height j in [0,H)
    ioff = (b * stride_ib + c * stride_ic
            + (f * OF + f02d) * stride_if
            + (oh * (H // OH) + ii2d) * stride_iw
            + ow02d + kk2d)
    # x[b, c, j, (oh*(H//OH)+ii)*stride_xh + (ow0+kk)*stride_xw]
    xoff = (ii2d * stride_xh + ow02d * stride_xw) + kk2d * stride_xw

    j = tl.load(idx_ptr + ioff)
    val = tl.load(x_ptr + b * stride_xb + c * stride_xc + j * stride_xh + xoff)

    res = tl.sum(val, 0) / (OF * (H // OH) * (W // OWd))
    optr = out_ptr + b * stride_ob + c * stride_oc + oh * stride_oh \
        + (tl.arange(0, 4) * (W // OWd)) * stride_ow
    tl.store(optr, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        OF = self.num_features
        OH, OWd = self.pool_output_size
        out = torch.empty((B, C, OH, OWd), device=x.device, dtype=x.dtype)

        grid = (B * C * OF * OH,)
        _gather_pool_kernel[grid](
            x, indices, out,
            H, W, OF,
            OH, OWd,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            indices.stride(0), indices.stride(1), indices.stride(2), indices.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        )
        return out
