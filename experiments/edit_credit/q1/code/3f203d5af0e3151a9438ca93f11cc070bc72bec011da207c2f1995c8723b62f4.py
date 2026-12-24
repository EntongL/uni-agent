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
    ob = tl.program_id(0)
    oc = tl.program_id(1)
    oh = tl.program_id(2)

    hi = tl.arange(0, 4)[:, None]
    wi = tl.arange(0, 4)[None, :]
    hm = hi < OH
    wm = wi < OWd

    hh = oh * (H // OH) + hi
    ww = wi * (W // OWd)

    base_x = x_ptr + ob * stride_xb + oc * stride_xc
    base_idx = idx_ptr + ob * stride_ib + oc * stride_ic

    j = tl.load(base_idx + hh * stride_iw + ww, mask=hm & wm, other=0)
    xoff = j * stride_xh + ww * stride_xw

    xsum = tl.zeros((4, 4), dtype=tl.float32)
    for f in tl.range(0, OF):
        val = tl.load(base_x + xoff, mask=hm & wm, other=0.0)
        xsum += val

    res = xsum / (OF * (H // OH) * (W // OWd))
    optr = out_ptr + ob * stride_ob + oc * stride_oc + oh * stride_oh + ww * stride_ow
    tl.store(optr, res, mask=hm & wm)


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

        grid = (B, C, OH)
        _gather_pool_kernel[grid](
            x, indices, out,
            H, W, OF,
            OH, OWd,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            indices.stride(0), indices.stride(1), indices.stride(2), indices.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        )
        return out
