import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr, rm1_ptr, rv1_ptr,
    w2_ptr, b2_ptr, rm2_ptr, rv2_ptr,
    out_ptr,
    c1, c2, hw, total,
    eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (batch, total)
    b = tl.program_id(0)
    c = tl.program_id(1)

    hw_offsets = tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < hw

    if c < c1:
        base = (b * c1 + c) * hw
        x = tl.load(x1_ptr + base + hw_offsets, mask=hw_mask, other=0.0)
        w = tl.load(w1_ptr + c)
        bias = tl.load(b1_ptr + c)
        rmean = tl.load(rm1_ptr + c)
        rvar = tl.load(rv1_ptr + c)
    else:
        cc = c - c1
        base = (b * c2 + cc) * hw
        x = tl.load(x2_ptr + base + hw_offsets, mask=hw_mask, other=0.0)
        w = tl.load(w2_ptr + cc)
        bias = tl.load(b2_ptr + cc)
        rmean = tl.load(rm2_ptr + cc)
        rvar = tl.load(rv2_ptr + cc)

    inv_std = tl.rsqrt(rvar + eps)
    y = (x - rmean) * inv_std * w + bias
    y = tl.where(hw_mask, y, 0.0)

    out_base = (b * total + c) * hw
    tl.store(out_ptr + out_base + hw_offsets, y, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.weight1 = torch.ones(num_features1)
        self.bias1 = torch.zeros(num_features1)
        self.running_mean1 = torch.zeros(num_features1)
        self.running_var1 = torch.ones(num_features1)
        self.weight2 = torch.ones(num_features2)
        self.bias2 = torch.zeros(num_features2)
        self.running_mean2 = torch.zeros(num_features2)
        self.running_var2 = torch.ones(num_features2)
        self.eps = 1e-5

    def forward(self, x1, x2):
        batch, c1, h, w = x1.shape
        c2 = x2.shape[1]
        hw = h * w
        total = c1 + c2

        out = torch.empty((batch, total, h, w), device=x1.device, dtype=x1.dtype)

        BLOCK_HW = 128
        grid = (batch, total)
        _bn_cat_kernel[grid](
            x1, x2,
            self.weight1, self.bias1, self.running_mean1, self.running_var1,
            self.weight2, self.bias2, self.running_mean2, self.running_var2,
            out,
            c1, c2, hw, total,
            self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
