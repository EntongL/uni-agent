import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pad(
    src_ptr,
    dst_ptr,
    s_n, s_c, s_h, s_w,
    d_n, d_c, d_h, d_w,
    src_h, src_w,
    dst_h, dst_w,
    batch, channels,
    pad,
    BLOCK: tl.constexpr,
):
    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    out_total = batch * channels * dst_h * dst_w

    for start in range(pid0 * BLOCK, out_total, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < out_total

        # linear output index -> (n, c, oh, ow)
        ow = offs % dst_w
        tmp = offs // dst_w
        oh = tmp % dst_h
        tmp = tmp // dst_h
        c = tmp % channels
        n = tmp // channels

        # source coordinates
        sh = oh - pad
        sw = ow - pad
        valid = (sh >= 0) & (sh < src_h) & (sw >= 0) & (sw < src_w) & mask

        src_off = n * s_n + c * s_c + sh * s_h + sw * s_w
        val = tl.load(src_ptr + src_off, mask=valid, other=0.0)
        val = tl.maximum(val, 0.0)

        dst_off = n * d_n + c * d_c + oh * d_h + ow * d_w
        tl.store(dst_ptr + dst_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, padding_size):
        super().__init__()
        self.padding_size = padding_size

    def forward(self, x):
        batch, channels, h, w = x.shape
        pad = self.padding_size
        dst_h = h + 2 * pad
        dst_w = w + 2 * pad
        out = torch.empty((batch, channels, dst_h, dst_w), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _relu_pad[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            h, w, dst_h, dst_w,
            batch, channels, pad,
            BLOCK=BLOCK,
        )
        return out
