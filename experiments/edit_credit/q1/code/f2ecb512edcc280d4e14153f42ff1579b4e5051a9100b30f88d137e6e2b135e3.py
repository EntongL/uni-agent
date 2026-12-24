import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W,
    kH, kW,
    BLOCK: tl.constexpr,
):
    # One program per spatial output position (oh, ow).
    # Writes a contiguous block of N*C*kH*kW values.
    pid = tl.program_id(0)
    n_oh = N * H
    oh = pid // n_oh
    rem = pid % n_oh
    n = rem // H
    ih = rem % H

    total = C * kH * kW
    idx = tl.arange(0, BLOCK)
    # decomp: c -> kh -> kw
    kw = idx % kW
    tmp = idx // kW
    kh = tmp % kH
    c = tmp // kH

    src_h = ih + kh
    src_w = oh + kw
    valid = (src_h < H) & (src_w < W)

    # source offset for x[n, c, src_h, src_w]
    src_off = ((n * C + c) * H + src_h) * W + src_w
    vals = tl.load(x_ptr + src_off, mask=valid, other=0.0)
    vals = tl.cos(vals)

    # output offset for out[n, oh, ow, c, kh, kw]
    # channels-first: ((n*(H) + oh)*W + ow)*total + idx
    dst_off = ((n * H + oh) * W + ow) * total + idx
    tl.store(out_ptr + dst_off, vals, mask=idx < total)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        N, C, H, W = x.shape
        fd = self.feature_dim
        if isinstance(fd, (tuple, list)):
            kH, kW = fd
        else:
            kH = kW = int(fd)

        out = torch.empty((N, H, W, C, kH, kW), device=x.device, dtype=x.dtype)
        total = C * kH * kW
        BLOCK = triton.next_power_of_2(total)
        grid = (N * H * W,)
        _cos_unfold_kernel[grid](
            x, out, N, C, H, W, kH, kW,
            BLOCK=BLOCK,
        )
        return out
