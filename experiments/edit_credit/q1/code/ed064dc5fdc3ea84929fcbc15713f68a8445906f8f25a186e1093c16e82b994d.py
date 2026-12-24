import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool_kernel(
    x_ptr, out_ptr,
    H, W, OF,
    OH, OWd,
    stride_xb, stride_xc, stride_xh, stride_xw,
    stride_ob, stride_oc, stride_oh, stride_ow,
):
    # one program per (b, c, oh, ow); reduce the OF output rows with [4] tiles.
    pid = tl.program_id(0)
    ow = pid % OWd
    bcfoh = pid // OWd
    oh = bcfoh % OH
    bcf = bcfoh // OH
    f = bcf % OF
    bc = bcf // OF
    c = bc % 3
    b = bc // 3

    kk = tl.arange(0, 4)              # [4]
    ow0 = ow * (W // OWd)             # scalar
    oh0 = oh * (H // OH)              # scalar

    # x[b, c, (oh0+kk)*stride_xh + (ow0+kk)*stride_xw]  (single-dim [4] tile)
    xoff = (oh0 + kk) * stride_xh + (ow0 + kk) * stride_xw
    val = tl.load(x_ptr + b * stride_xb + c * stride_xc + xoff)   # [4]
    acc = tl.sum(val)

    optr = out_ptr + b * stride_ob + c * stride_oc + oh * stride_oh + ow * stride_ow
    tl.atomic_add(optr, acc)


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
        denom = OF * (H // OH) * (W // OWd)

        out = torch.zeros((B, C, OH, OWd), device=x.device, dtype=x.dtype)
        grid = (B * C * OF * OH * OWd,)
        _pool_kernel[grid](
            x, out,
            H, W, OF,
            OH, OWd,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        )
        out = out / denom
        return out
