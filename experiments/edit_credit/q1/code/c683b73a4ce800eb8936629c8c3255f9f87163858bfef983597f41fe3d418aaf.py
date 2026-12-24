import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_dim1_kernel(Xp, Outp,
                      D2, D3, K,
                      BLOCK_K: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // D2
    d2 = pid % D2

    acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for kb in range(0, K, BLOCK_K):
        ks = kb + tl.arange(0, BLOCK_K)
        ts = tl.arange(0, BLOCK_T)
        offs = row * (D2 * D3 * K) + d2 * (D3 * K) + tl.arange(0, D3)[:, None] * K + ks[None, :]
        vals = tl.load(Xp + offs).to(tl.float32)
        vals = tl.where(ks[None, :] < K, vals, 1.0)
        acc += tl.sum(vals, axis=1)

    o = row * D2 * D3 + d2 * D3 + tl.arange(0, D3)
    tl.store(Outp + o, acc)


@triton.jit
def _xor_kernel(Pp, Op, Outp,
                D2, D3,
                BLOCK_D2: tl.constexpr, BLOCK_D3: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // D2
    d2 = pid % D2

    ts = tl.arange(0, BLOCK_D3)
    p = tl.load(Pp + row * D2 * D3 + d2 * D3 + ts)
    o = tl.load(Op + d2 * D3 + ts)

    # exact round-trip float32 -> int64 (value bits, sign-bit XOR)
    pf = p.to(tl.int32, bitcast=True)
    hi = (pf & 0x7FFFFFFF).to(tl.int64)
    sb = (pf & 0x80000000).to(tl.int64)
    pv = (hi << 32) ^ sb

    of = o.to(tl.int32, bitcast=True)
    hi2 = (of & 0x7FFFFFFF).to(tl.int64)
    sb2 = (of & 0x80000000).to(tl.int64)
    ov = (hi2 << 32) ^ sb2

    r = pv ^ ov

    # int64 -> float32 (value bits, sign-bit XOR)
    v = r & 0xFFFFFFFF
    hi3 = (v >> 32).to(tl.int32)
    sb3 = (v & 0x80000000).to(tl.int32)
    rb = hi3 ^ sb3

    out = rb.to(tl.float32, bitcast=True)
    tl.store(Outp + row * D2 * D3 + d2 * D3 + ts, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        B, D1, D2, D3 = x.shape
        K = D1 * D3
        other = self.other.contiguous()

        P = torch.empty((B, D2, D3), dtype=torch.float32, device=x.device)
        OUT = torch.empty((B, D2, D3), dtype=torch.float32, device=x.device)

        _prod_dim1_kernel[(B * D2,)](x, P, D2, D3, K,
                                     BLOCK_K=32, BLOCK_T=64)
        _xor_kernel[(B * D2,)](P, other, OUT, D2, D3,
                               BLOCK_D2=64, BLOCK_D3=64)
        return OUT
