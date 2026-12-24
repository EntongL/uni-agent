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

    ow0 = tl.arange(0, 4) * (W // OWd)   # [4]
    offs = tl.arange(0, 16)              # [16]
    ii = offs // 4                       # [16]
    kk = offs % 4                        # [16]

    # indices[(b,c,f, oh*(H//OH)+ii, ow0+kk)] -> height j in [0,H)
    idx_off = (b * stride_ib + c * stride_ic + f * stride_if
               + (oh * (H // OH) + ii) * stride_iw + (ow0 + kk))
    j = tl.load(idx_ptr + idx_off)                      # [16]

    # x[(b,c, j, (oh*(H//OH)+ii)*stride_xh + (ow0+kk)*stride_xw)]
    x_off = (oh * (H // OH) + ii) * stride_xh \
        + (ow0 + kk) * stride_xw + j[:, None] * stride_xh   # [16,1]
    val = tl.load(x_ptr + b * stride_xb + c * stride_xc + x_off)  # [16,1]

    res = tl.sum(val, 1) / (OF * (H // OH) * (W // OWd))   # [16]

    optr = out_ptr + b * stride_ob + c * stride_oc + oh * stride_oh \
        + tl.arange(0, 4) * stride_ow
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
