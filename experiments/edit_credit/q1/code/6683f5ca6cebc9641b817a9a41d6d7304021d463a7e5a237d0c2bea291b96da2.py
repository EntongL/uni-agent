import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, wsum_ptr, sqsum_ptr,
    channels, hw, batch,
    BLOCK_HW: tl.constexpr,
):
    # grid: (channels, batch) -> one program per (channel, batch), coalesced along hw
    c = tl.program_id(0)
    b = tl.program_id(1)

    base = (b * channels + c) * hw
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
def _bn_norm_kernel(
    x1_ptr, x2_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    ws1_ptr, sq1_ptr, ws2_ptr, sq2_ptr, out_ptr,
    c1, c2, hw, total, batch, eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (c1 + c2, batch) -> one program per (channel, batch)
    c = tl.program_id(0)
    b = tl.program_id(1)
    inv_b = 1.0 / batch

    if c < c1:
        s = tl.sum(tl.load(ws1_ptr + c * batch + tl.arange(0, BLOCK_HW)))
        sq = tl.sum(tl.load(sq1_ptr + c * batch + tl.arange(0, BLOCK_HW)))
        x_ptr = x1_ptr
        w = tl.load(w1_ptr + c)
        bias = tl.load(b1_ptr + c)
        ch = c1
        obase = (b * total + c) * hw
    else:
        cc = c - c1
        s = tl.sum(tl.load(ws2_ptr + cc * batch + tl.arange(0, BLOCK_HW)))
        sq = tl.sum(tl.load(sq2_ptr + cc * batch + tl.arange(0, BLOCK_HW)))
        x_ptr = x2_ptr
        w = tl.load(w2_ptr + cc)
        bias = tl.load(b2_ptr + cc)
        ch = c2
        obase = (b * total + c1 + cc) * hw

    mean = s * inv_b
    var = sq * inv_b - mean * mean
    inv_std = tl.rsqrt(var + eps)

    if c < c1:
        base = (b * c1 + c) * hw
    else:
        base = (b * c2 + (c - c1)) * hw
    for start in range(0, hw, BLOCK_HW):
        offs = start + tl.arange(0, BLOCK_HW)
        mask = offs < hw
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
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

        ws1 = torch.empty(c1 * batch, device=dev, dtype=torch.float32)
        sq1 = torch.empty(c1 * batch, device=dev, dtype=torch.float32)
        ws2 = torch.empty(c2 * batch, device=dev, dtype=torch.float32)
        sq2 = torch.empty(c2 * batch, device=dev, dtype=torch.float32)

        BLOCK_HW = 128
        _bn_stats_kernel[(c1, batch)](x1, ws1, sq1, c1, hw, batch, BLOCK_HW=BLOCK_HW)
        _bn_stats_kernel[(c2, batch)](x2, ws2, sq2, c2, hw, batch, BLOCK_HW=BLOCK_HW)
        _bn_norm_kernel[(total, batch)](
            x1, x2, w1, b1, w2, b2, ws1, sq1, ws2, sq2, out,
            c1, c2, hw, total, batch, self.eps, BLOCK_HW=BLOCK_HW,
        )
        return out
