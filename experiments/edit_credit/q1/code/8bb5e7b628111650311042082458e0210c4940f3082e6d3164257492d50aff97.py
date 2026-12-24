import torch
import triton
import triton.language as tl


@triton.jit
def _kern(xp, op, n, xv, T, S, B: tl.constexpr):
    pid = tl.program_id(0)
    for s in tl.range(0, T):
        base = (pid * T + s) * B
        offs = base + tl.arange(0, B)
        m = offs < n
        x = tl.load(xp + offs, mask=m)
        # int32 bit decomposition (all int32 arithmetic)
        a = (x // 65536) & 65535
        c = x & 65535
        # constant decomposition of scalar xv
        av = (xv // 65536) & 65535
        cv = xv & 65535
        # carryless multiplication via 16 single-bit interleaved lanes
        # (bitwise ops act lane-wise and never carry across lanes)
        A = (a // 2) + (2 * (a & 1))
        B2 = (av // 2) + (2 * (av & 1))
        C = (c // 2) + (2 * (c & 1))
        D = (cv // 2) + (2 * (cv & 1))
        AB = A * B2
        CD = C * D
        # parity / popcount per lane
        pa = tl.sum(AB & 1)
        pc = tl.sum(CD & 1)
        pb = tl.sum((AB // 2) & 1)
        pd = tl.sum((CD // 2) & 1)
        # XOR bit counts from parity sums
        ax = pa + pb + tl.min(pa * pb, 1)
        cx = pc + pd + tl.min(pc * pd, 1)
        # reconstruct halfword XORs from 16 single-bit interleaved lanes
        hax = (ax & 1) + (ax // 2)
        hcx = (cx & 1) + (cx // 2)
        # where(x_xor > 0, x, x_xor); select per element via max
        sel = (ax | cx) != 0
        xh = tl.max(tl.where(sel, x, -2147483648))
        xxh = (hax * 65536) + hcx
        res = tl.max(tl.where(sel, xxh, xh))
        tl.store(op + offs, res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, in_channels, bitwise_xor_value):
        super().__init__()
        self.in_channels = in_channels
        self.bitwise_xor_value = bitwise_xor_value

    def forward(self, x):
        x = x.int()
        n = x.numel()
        xf = x.reshape(-1)
        B = 512
        G = triton.cdiv(n, B)
        if G > 65535:
            G = 65535
        T = triton.cdiv(n, G * B)
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        _kern[(G,)](xf, out, n, self.bitwise_xor_value, T, n, B=B)
        return out.reshape(x.shape)


def get_inputs():
    return [torch.randn(3, 5, 200, 200).int()]


def get_init_inputs():
    return [3, 10]
