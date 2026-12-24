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
    o = pid % OWd
    bc = pid // OWd
    c = bc % 3
    b = bc // 3

    oh = o // (W // OWd)
    ow = o % (W // OWd)
    oh0 = oh * (H // OH)
    ow0 = ow * (W // OWd)

    offs = tl.arange(0, 16)
    ii = offs // 4
    kk = offs % 4

    j = tl.load(idx_ptr + b * stride_ib + c * stride_ic
                + tl.arange(0, OF) * stride_if
                + (oh0 + ii) * stride_iw + (ow0 + kk))
    flat_in = (j * stride_xh + (ow0 + kk) * stride_xw).to(tl.int64)
    flat_out = (flat_in // 16).to(tl.int32)

    vals = tl.load(x_ptr + b * stride_xb + c * stride_xc + flat_out)
    out_val = tl.sum(vals, 0) / (OF * (H // OH) * (W // OWd))

    optr = out_ptr + b * stride_ob + c * stride_oc + oh * stride_oh + ow * stride_ow
    tl.store(optr, out_val)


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

        grid = (B * C * OH * OWd,)
        _gather_pool_kernel[grid](
            x, indices, out,
            H, W, OF,
            OH, OWd,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            indices.stride(0), indices.stride(1), indices.stride(2), indices.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        )
        return out
