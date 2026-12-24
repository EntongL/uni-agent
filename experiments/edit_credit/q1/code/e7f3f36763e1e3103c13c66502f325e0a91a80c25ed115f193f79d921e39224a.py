import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x1_ptr, x2_ptr, wsum_ptr, sqsum_ptr,
    c1, c2, hw, batch,
    BLOCK_HW: tl.constexpr,
):
    # grid: (batch, c1 + c2)
    pid = tl.program_id(0)
    b = tl.program_id(1)

    if pid < c1:
        x_ptr = x1_ptr
        c = pid
        ch = c1
    else:
        x_ptr = x2_ptr
        c = pid - c1
        ch = c2

    base = (b * ch + c) * hw
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    tl.store(wsum_ptr + c * batch + b, s)
    tl.store(sqsum_ptr + c * batch + b, sq)


@triton.jit
def _bn_fused_kernel(
    x1_ptr, x2_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    wsum_ptr, sqsum_ptr, out_ptr,
    c1, c2, hw, batch, eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (batch,)
    b = tl.program_id(0)
    total = c1 + c2
    inv_b = 1.0 / batch

    for c in range(0, c1):
        s = tl.sum(tl.load(wsum_ptr + c * batch + tl.arange(0, BLOCK_HW)))
        sq = tl.sum(tl.load(sqsum_ptr + c * batch + tl.arange(0, BLOCK_HW)))
        mean = s * inv_b
        var = sq * inv_b - mean * mean
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(w1_ptr + c)
        bias = tl.load(b1_ptr + c)
        base = (b * c1 + c) * hw
        obase = (b * total + c) * hw
        for start in range(0, hw, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            x = tl.load(x1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * inv_std * w + bias
            tl.store(out_ptr + obase + offs, y, mask=mask)

    for c in range(0, c2):
        s = tl.sum(tl.load(wsum_ptr + (c1 + c) * batch + tl.arange(0, BLOCK_HW)))
        sq = tl.sum(tl.load(sqsum_ptr + (c1 + c) * batch + tl.arange(0, BLOCK_HW)))
        mean = s * inv_b
        var = sq * inv_b - mean * mean
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(w2_ptr + c)
        bias = tl.load(b2_ptr + c)
        base = (b * c2 + c) * hw
        obase = (b * total + c1 + c) * hw
        for start in range(0, hw, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            x = tl.load(x2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * inv_std * w + bias
            tl.store(out_ptr + obase + offs, y, mask=mask)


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

        wsum = torch.empty(total * batch, device=dev, dtype=torch.float32)
        sqsum = torch.empty(total * batch, device=dev, dtype=torch.float32)

        BLOCK_HW = 128
        _bn_stats_kernel[(total, batch)](
            x1, x2, wsum, sqsum, c1, c2, hw, batch, BLOCK_HW=BLOCK_HW,
        )
        _bn_fused_kernel[(batch,)](
            x1, x2, w1, b1, w2, b2, wsum, sqsum, out,
            c1, c2, hw, batch, self.eps, BLOCK_HW=BLOCK_HW,
        )
        return out
