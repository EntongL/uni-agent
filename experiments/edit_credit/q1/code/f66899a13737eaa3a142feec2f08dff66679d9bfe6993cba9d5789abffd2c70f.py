import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_pad_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    N, C, H, W,
    pad_l, pad_r, pad_t, pad_b,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # output spatial dims
    out_h = H + pad_t + pad_b
    out_w = W + pad_l + pad_r
    total = N * C * out_h * out_w
    # loop over output elements in tiles
    for start in range(0, total, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        # decompose idx into n, c, oh, ow
        ow = idx % out_w
        tmp = idx // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % C
        n = tmp // C
        # source coords
        sh = oh - pad_t
        sw = ow - pad_l
        in_mask = mask & (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
        # input index: ((n*C + c)*H + sh)*W + sw
        in_idx = ((n * C + c) * H + sh) * W + sw
        x = tl.load(x_ptr + in_idx, mask=in_mask, other=0.0)
        val = tl.cos(x)
        # bias index: c (bias shape (C,1,1))
        b = tl.load(bias_ptr + c, mask=mask, other=0.0)
        tl.store(out_ptr + idx, val + b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_dims, bias_shape):
        super().__init__()
        self.padding_dims = padding_dims
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        pad_l, pad_r, pad_t, pad_b = self.padding_dims
        N, C, H, W = x.shape
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        total = N * C * out_h * out_w
        BLOCK = 1024
        grid = (256,)
        _cos_pad_bias_kernel[grid](
            x, self.bias, out,
            N, C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
