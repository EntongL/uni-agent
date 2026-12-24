import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, C, H, W,
    OF, OW,
    OH, OWd,
    stride_xb, stride_xc, stride_xh, stride_xw,
    stride_ib, stride_ic, stride_if, stride_iw,
    stride_ob, stride_oc, stride_oh, stride_ow,
):
    ob = tl.program_id(0)
    oc = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    h_start = oh * (H // OH)
    w_start = ow * (W // OWd)

    h_idx = h_start + tl.arange(0, H // OH)
    w_idx = w_start + tl.arange(0, W // OWd)

    base_x = x_ptr + ob * stride_xb + oc * stride_xc
    base_idx = idx_ptr + ob * stride_ib + oc * stride_ic

    hcol = tl.broadcast_to(h_idx[:, None], (H // OH, W // OWd))
    wrow = tl.broadcast_to(w_idx[None, :], (H // OH, W // OWd))

    xsum = tl.zeros((H // OH, W // OWd), dtype=tl.float32)
    for f in tl.range(0, OF):
        iptr = base_idx + f * stride_if
        for k in tl.range(0, OWd):
            wcol = wrow[:, k]
            j = tl.load(iptr + hcol * stride_iw + wcol)
            val = tl.load(base_x + j * stride_xh + wcol * stride_xw)
            xsum += val

    denom = OF * (H // OH) * (W // OWd)
    res = xsum / denom

    outp = out_ptr + ob * stride_ob + oc * stride_oc + oh * stride_oh + ow * stride_ow
    tl.store(outp, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        OF, OW = self.num_features, indices.shape[-1]
        OH, OWd = self.pool_output_size
        out = torch.empty((B, C, OH, OWd), device=x.device, dtype=x.dtype)

        grid = (B, C, OH, OWd)
        _gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W,
            OF, OW,
            OH, OWd,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            indices.stride(0), indices.stride(1), indices.stride(2), indices.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        )
        return out
