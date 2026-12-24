import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_expm1_bias_kernel(x_ptr, bias_ptr, out_ptr,
                            n_elem, in_h, in_w, in_c,
                            out_h, out_w, out_c,
                            BLOCK: tl.constexpr):
    total = n_elem
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for off in range(pid * BLOCK, total, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        # output layout: (batch, out_c, out_h, out_w), channel-major contiguous
        oc = idx // (out_h * out_w)
        rem = idx % (out_h * out_w)
        oh = rem // out_w
        ow = rem % out_w
        # input coords: subtract pad of 1 on each side
        ic = oc - 1
        ih = oh - 1
        iw = ow - 1
        valid = (ic >= 0) & (ic < in_c) & (ih >= 0) & (ih < in_h) & (iw >= 0) & (iw < in_w)
        in_idx = (ic * in_h + ih) * in_w + iw
        x = tl.load(x_ptr + in_idx, mask=valid & mask, other=0.0)
        e = tl.exp(x) - 1.0
        b = tl.load(bias_ptr + ic, mask=valid & mask, other=0.0)
        tl.store(out_ptr + idx, e + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, bias_shape):
        super().__init__()
        self.padding_size = padding_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        b, c, h, w = x.shape
        pl, pr, pt, pb = self.padding_size
        out_c = c + pl + pr
        out_h = h + pt + pb
        out_w = w + pl + pr
        out = torch.empty((b, out_c, out_h, out_w), device=x.device, dtype=x.dtype)
        n_elem = out.numel()
        BLOCK = 4096
        grid = (256,)
        _pad_expm1_bias_kernel[grid](
            x, self.bias, out,
            n_elem, h, w, c,
            out_h, out_w, out_c,
            BLOCK=BLOCK,
        )
        return out
