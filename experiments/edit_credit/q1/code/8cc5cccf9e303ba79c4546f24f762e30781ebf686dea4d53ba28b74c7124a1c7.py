import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_batch_stats_kernel(
    x_ptr, mean_ptr, var_ptr,
    channels, hw, batch,
    BLOCK: tl.constexpr,
):
    # grid: (channels,)
    c = tl.program_id(0)
    # sum over all batch and hw
    total = batch * hw
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, total, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total
        # element (n, hw_idx) for channel c is at n*hw + hw_idx, channels stride hw
        idx = offs
        # map linear index over (batch, hw) to pointer offset: (n*hw + hwi), channel stride = hw
        n = idx // hw
        hwi = idx % hw
        ptr_off = (n * channels + c) * hw + hwi
        v = tl.load(x_ptr + ptr_off, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    mean = s / total
    var = sq / total - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr,
    w1_ptr, b1_ptr, m1_ptr, v1_ptr,
    w2_ptr, b2_ptr, m2_ptr, v2_ptr,
    out_ptr,
    c1, c2, hw, total, batch,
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
        mean = tl.load(m1_ptr + c)
        var = tl.load(v1_ptr + c)
    else:
        cc = c - c1
        base = (b * c2 + cc) * hw
        src = x2_ptr + base
        w = tl.load(w2_ptr + cc)
        bias = tl.load(b2_ptr + cc)
        mean = tl.load(m2_ptr + cc)
        var = tl.load(v2_ptr + cc)

    inv_std = tl.rsqrt(var + eps)

    out_base = (b * total + c) * hw
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        x = tl.load(src + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * inv_std * w + bias
        y = tl.where(mask, y, 0.0)
        tl.store(out_ptr + out_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.weight1 = torch.ones(num_features1)
        self.bias1 = torch.zeros(num_features1)
        self.weight2 = torch.ones(num_features2)
        self.bias2 = torch.zeros(num_features2)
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
        w2 = self.weight2.to(dev)
        b2 = self.bias2.to(dev)

        m1 = torch.empty(c1, device=dev, dtype=torch.float32)
        v1 = torch.empty(c1, device=dev, dtype=torch.float32)
        m2 = torch.empty(c2, device=dev, dtype=torch.float32)
        v2 = torch.empty(c2, device=dev, dtype=torch.float32)

        BLOCK = 1024
        _bn_batch_stats_kernel[(c1,)](x1, m1, v1, c1, hw, batch, BLOCK=BLOCK)
        _bn_batch_stats_kernel[(c2,)](x2, m2, v2, c2, hw, batch, BLOCK=BLOCK)

        BLOCK_HW = 128
        grid = (batch, total)
        _bn_cat_kernel[grid](
            x1, x2,
            w1, b1, m1, v1,
            w2, b2, m2, v2,
            out,
            c1, c2, hw, total, batch,
            self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
