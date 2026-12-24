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

    if c < c1:
        base = (b * c1 + c) * hw
        src = x1_ptr + base
        w = tl.load(w1_ptr + c)
        bias = tl.load(b1_ptr + c)
        rmean = tl.load(rm1_ptr + c)
        rvar = tl.load(rv1_ptr + c)
    else:
        cc = c - c1
        base = (b * c2 + cc) * hw
        src = x2_ptr + base
        w = tl.load(w2_ptr + cc)
        bias = tl.load(b2_ptr + cc)
        rmean = tl.load(rm2_ptr + cc)
        rvar = tl.load(rv2_ptr + cc)

    inv_std = tl.rsqrt(rvar + eps)

    out_base = (b * total + c) * hw
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        x = tl.load(src + offs, mask=mask, other=0.0)
        y = (x - rmean) * inv_std * w + bias
        y = tl.where(mask, y, 0.0)
        tl.store(out_ptr + out_base + offs, y, mask=mask)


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

        dev = x1.device
        out = torch.empty((batch, total, h, w), device=dev, dtype=x1.dtype)

        w1 = self.weight1.to(dev)
        b1 = self.bias1.to(dev)
        rm1 = self.running_mean1.to(dev)
        rv1 = self.running_var1.to(dev)
        w2 = self.weight2.to(dev)
        b2 = self.bias2.to(dev)
        rm2 = self.running_mean2.to(dev)
        rv2 = self.running_var2.to(dev)

        BLOCK_HW = 128
        grid = (batch, total)
        _bn_cat_kernel[grid](
            x1, x2,
            w1, b1, rm1, rv1,
            w2, b2, rm2, rv2,
            out,
            c1, c2, hw, total,
            self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
