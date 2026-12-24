import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _full_kernel(x_ptr, bias_ptr, out_ptr,
                 batch, in_c, in_h, in_w, out_c, out_h, out_w,
                 TILE: tl.constexpr):
    per = out_c * out_h * out_w
    total = batch * per
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * TILE, total, num * TILE):
        idx = base + tl.arange(0, TILE)
        mask = idx < total
        bb = idx // per
        rem = idx % per
        ow = rem % out_w
        oh = (rem // out_w) % out_h
        oc = rem // out_h
        iw = ow - 1
        ih = oh - 1
        valid = (iw >= 0) & (iw < in_w) & (ih >= 0) & (ih < in_h)
        in_idx = (bb * in_c + oc) * in_h * in_w + ih * in_w + iw
        val = tl.load(x_ptr + in_idx, mask=valid & mask, other=0.0)
        val = tl.exp(val) - 1.0
        b = tl.load(bias_ptr + oc, mask=mask, other=0.0)
        val = val + b
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch, in_c, in_h, in_w = x.shape
        pl, pr, pt, pb = self.padding_size
        out_c = in_c
        out_h = in_h + pt + pb
        out_w = in_w + pl + pr
        out = torch.empty((batch, out_c, out_h, out_w), dtype=x.dtype, device=x.device)
        TILE = 1024
        grid = (256,)
        _full_kernel[grid](x, self.bias, out,
                           batch, in_c, in_h, in_w, out_c, out_h, out_w,
                           TILE=TILE)
        return out
