import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_fused_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    channels, hw, batch, total, out_c_offset, eps,
    BLOCK_HW: tl.constexpr,
):
    # grid: (channels,) -> one program per channel
    # Coalesced: within each batch we read a contiguous hw run for this channel.
    c = tl.program_id(0)

    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for n in range(0, batch):
        base = (n * channels + c) * hw
        for start in range(0, hw, BLOCK_HW):
            offs = start + tl.arange(0, BLOCK_HW)
            mask = offs < hw
            v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            s += tl.sum(v)
            sq += tl.sum(v * v)

    total_elems = batch * hw
    mean = s / total_elems
    var = sq / total_elems - mean * mean
    inv_std = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + c)
    bias = tl.load(b_ptr + c)

    for n in range(0, batch):
        base = (n * channels + c) * hw
        obase = (n * total + c + out_c_offset) * hw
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

        BLOCK_HW = 128
        _bn_fused_kernel[(c1,)](
            x1, w1, b1, out, c1, hw, batch, total, 0, self.eps, BLOCK_HW=BLOCK_HW,
        )
        _bn_fused_kernel[(c2,)](
            x2, w2, b2, out, c2, hw, batch, total, c1, self.eps, BLOCK_HW=BLOCK_HW,
        )
        return out
