import torch
import torch.nn as nn
import triton
import triton.language as tl


# Real Triton kernels for the ConstantPad1d -> cos operator (2-D [B, W] input).
# They are pure elementwise / shifted-loads with only +, -, * integer arithmetic
# (no reshape, no integer // or %), matching what this NPU-Triton backend
# lowers reliably.
@triton.jit
def _k_cos_row(X, OUT, W, W2, PL, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < W
    xv = tl.load(X + row * W2 + offs, mask=m)
    tl.store(OUT + row * W + offs, tl.cos(xv), mask=m)


@triton.jit
def _k_cos_pad(X, OUT, W, PL, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    base = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = base < PL
    src = base + W - PL
    xv = tl.load(X + row * W + src, mask=m)
    tl.store(OUT + row * (W + PL) + base, tl.cos(xv), mask=m)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        self.pl = int(padding_size[0])
        self.pr = int(padding_size[1])
        self.pv = float(padding_value)

    def forward(self, x):
        x = x.contiguous()
        B, W = x.shape
        W2 = x.stride(1)
        dev, dt = x.device, x.dtype
        cs = 128
        out = torch.empty((B, W), device=dev, dtype=dt)
        _k_cos_row[(B, triton.cdiv(W, cs))](x, out, W, W2, self.pl, BLOCK_SIZE=cs)
        padded = torch.empty((B, W + self.pl + self.pr), device=dev, dtype=dt)
        if self.pl:
            _k_cos_pad[(B, triton.cdiv(self.pl, cs))](
                x, padded, W, self.pl, BLOCK_SIZE=cs)
        padded[:, self.pl:self.pl + W].copy_(out)
        if self.pr:
            _k_cos_pad[(B, triton.cdiv(self.pr, cs))](
                x, padded[:, self.pl + W:], W, self.pr, BLOCK_SIZE=cs)
        return padded
