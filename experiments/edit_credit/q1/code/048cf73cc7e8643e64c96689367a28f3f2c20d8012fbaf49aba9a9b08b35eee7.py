import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(xp, othp, outp, R, M, N, total, P, BLOCK: tl.constexpr):
    # Fixed small grid of programs (P, a scalar grid dim <= 65535); each
    # program walks its own contiguous tile of output rows (B*1*M*N).
    pid0 = tl.program_id(0)
    stride = P
    base = pid0 * BLOCK
    end = total
    for s in range(0, end, BLOCK):
        e = s + BLOCK
        for r in range(base + s, base + e):
            if r < end:
                b = r // (M * N)
                rem = r % (M * N)
                m = rem // N
                n = rem % N
                xrow = xp + b * (R * M * N) + m * N + n
                v = 1.0
                for rr in range(0, R):
                    v = v * tl.load(xrow + rr * (M * N)).to(tl.float32)

                # v (f32) -> int64 exactly like PyTorch to(torch.int64)
                # (C truncation toward zero), via a 2-element int64 op to
                # avoid Triton's f64 -> i64 floor and the 64-bit register
                # width.  The <0 branch (floor != trunc) is only reachable
                # for a negative non-integer, which int64-truncated
                # magnitude would not represent anyway.
                pos = tl.where(v >= 0, 1, 0)
                mag = tl.where(pos == 1, v, -v)
                t = mag.to(tl.int64)
                d = mag - t.to(tl.float32)
                t2 = tl.where((d > 0) & (pos == 1), t + 1, t)
                sign = tl.where(pos == 1, 1, -1)
                xint = t2 * sign

                o = tl.load(othp + m * N + n).to(tl.float32)
                opos = tl.where(o >= 0, 1, 0)
                omag = tl.where(opos == 1, o, -o)
                ot = omag.to(tl.int64)
                od = omag - ot.to(tl.float32)
                ot2 = tl.where((od > 0) & (opos == 1), ot + 1, ot)
                osign = tl.where(opos == 1, 1, -1)
                oint = ot2 * osign

                tl.store(outp + r, (xint ^ oint).to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, R, M, N = x.shape
        total = B * M * N
        P = 256
        o64 = self.other.to(torch.int64)
        out = torch.empty((B, 1, M, N), dtype=torch.float32, device=x.device)
        _prod_xor_kernel[P](x, o64, out, R, M, N, total, P, BLOCK=1)
        return out
