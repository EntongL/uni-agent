import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(Xp, Pp,
                 D2, D3,
                 BLOCK_K: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // D2
    d2 = pid % D2
    base = row * (3 * D2 * D3) + d2 * D3

    ts = tl.arange(0, BLOCK_T)
    acc = tl.zeros((BLOCK_T,), dtype=tl.float32) + 1.0
    start = 0
    while start < 192:
        kk = start + tl.arange(0, BLOCK_K)
        offs = base + kk[:, None] * D3 + ts[None, :]
        x = tl.load(Xp + offs, mask=kk[:, None] < 192, other=0.0).to(tl.float32)
        acc = tl.sum(x * acc[None, :], axis=0)     # fp32 product, ascending k order
        start += BLOCK_K

    tl.store(Pp + row * D2 * D3 + d2 * D3 + ts, acc, mask=ts < D3)


@triton.jit
def _xor_kernel(Pp, Op, Outp,
                D2, D3,
                BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // D2
    d2 = pid % D2

    ts = tl.arange(0, BLOCK_T)
    m = ts < D3
    p = tl.load(Pp + row * D2 * D3 + d2 * D3 + ts, mask=m, other=0.0)
    o = tl.load(Op + d2 * D3 + ts, mask=m, other=0.0)

    # float32 -> int64 : (value_bits << 32) ^ sign_bit
    pf = p.to(tl.int32, bitcast=True)
    hi = (pf & 0x7FFFFFFF).to(tl.int64)
    sb = (pf & 0x80000000).to(tl.int64)
    pv = (hi << 32) ^ sb

    of = o.to(tl.int32, bitcast=True)
    hi2 = (of & 0x7FFFFFFF).to(tl.int64)
    sb2 = (of & 0x80000000).to(tl.int64)
    ov = (hi2 << 32) ^ sb2

    r = pv ^ ov

    # int64 -> float32 : (value_bits) ^ sign_bit
    v = r & 0xFFFFFFFF
    hi3 = (v >> 32).to(tl.int32)
    sb3 = (v & 0x80000000).to(tl.int32)
    rb = hi3 ^ sb3

    out = rb.to(tl.float32, bitcast=True)
    tl.store(Outp + row * D2 * D3 + d2 * D3 + ts, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, D1, D2, D3 = x.shape
        other = self.other.contiguous()

        P = torch.empty((B, D2, D3), dtype=torch.float32, device=x.device)
        OUT = torch.empty((B, D2, D3), dtype=torch.float32, device=x.device)

        _prod_kernel[(B * D2,)](x, P, D2, D3, BLOCK_K=32, BLOCK_T=64)
        _xor_kernel[(B * D2,)](P, other, OUT, D2, D3, BLOCK_T=64)
        return OUT
