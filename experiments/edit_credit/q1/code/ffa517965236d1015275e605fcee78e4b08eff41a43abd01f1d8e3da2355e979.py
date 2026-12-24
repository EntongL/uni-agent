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

    ii = tl.arange(0, 4)        # output spatial row -> indices row (height axis)
    f0 = tl.arange(0, 16)       # output spatial col -> indices col (width axis)

    # indices[b, c, f, oh*(H//OH)+ii, ow0+f0]  ->  shape [4,16]
    ioff = (b * stride_ib + c * stride_ic + f * stride_if
            + (oh * (H // OH) + ii[:, None]) * stride_iw
            + (tl.arange(0, 4)[None, :] * (W // OWd) + f0[None, :]))
    j = tl.load(idx_ptr + ioff)   # [4,16]

    # x[b, c, j, (oh*(H//OH)+ii)*stride_xh + (ow0+f0)*stride_xw]  ->  [4,16]
    xoff = (oh * (H // OH) + ii[:, None]) * stride_xh \
        + (tl.arange(0, 4)[None, :] * (W // OWd) + f0[None, :]) * stride_xw
    val = tl.load(x_ptr + b * stride_xb + c * stride_xc
                  + j[:, :, None] * stride_xh + xoff)   # [4,16,1]

    # average over the 16 output spatial cols (f0)
    res = tl.sum(val, 1) / (OF * (H // OH) * (W // OWd))   # [4,1]

    optr = out_ptr + b * stride_ob + c * stride_oc + oh * stride_oh \
        + tl.arange(0, 4)[:, None] * stride_ow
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
