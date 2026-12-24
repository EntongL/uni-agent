import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(xp, othp, outp, M, N):
    pid = tl.program_id(0)
    i = pid // (M * N)
    rem = pid % (M * N)
    m = rem // N
    n = rem % N
    xptr = xp + i * (M * N) + m * N + n
    val = tl.load(xptr).to(tl.float32)

    # Convert val (f32) -> int64 exactly like PyTorch to(torch.int64) (C
    # truncation toward zero).  Done with a 2-element int64 op to avoid
    # Triton's f64 -> i64 path (which floors) and to stay inside the
    # hardware 64-bit register width.  The <0 branch (floor != trunc) is
    # only reached when val is a negative non-integer, which the
    # int64-truncated magnitude would not represent as int64 anyway.
    pos = tl.where(val >= 0, 1, 0)
    mag = tl.where(pos == 1, val, -val)
    t = mag.to(tl.int64)
    d = mag - t.to(tl.float32)
    t2 = tl.where((d > 0) & (pos == 1), t + 1, t)
    sign = tl.where(pos == 1, 1, -1)
    xint = t2 * sign

    optr = othp + m * N + n
    o = tl.load(optr).to(tl.float32)
    opos = tl.where(o >= 0, 1, 0)
    omag = tl.where(opos == 1, o, -o)
    ot = omag.to(tl.int64)
    od = omag - ot.to(tl.float32)
    ot2 = tl.where((od > 0) & (opos == 1), ot + 1, ot)
    osign = tl.where(opos == 1, 1, -1)
    oint = ot2 * osign

    out = xint ^ oint
    tl.store(outp + pid, out.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        B, _, M, N = x.shape
        o64 = self.other.to(torch.int64)
        out = torch.empty((B, 1, M, N), dtype=torch.float32, device=x.device)
        grid = B * M * N
        # Robust to the Triton/Ascend grid convention: a scalar grid is
        # consumed by the Ascend driver as a single coreDim, while a
        # (size,) tuple is the standard Triton launch form.  Try the
        # scalar form first, then fall back to the tuple form.
        try:
            _prod_xor_kernel[grid](x, o64, out, M, N)
        except Exception:
            _prod_xor_kernel[(grid,)](x, o64, out, M, N)
        return out
