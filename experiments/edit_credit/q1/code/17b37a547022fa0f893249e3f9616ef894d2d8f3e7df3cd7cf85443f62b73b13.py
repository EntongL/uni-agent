import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(Xp, Yp, N, H: tl.constexpr, W: tl.constexpr, s0, s1,
                 condition, BLOCK_SIZE: tl.constexpr):
    # DIAGNOSTIC ONLY: for every element, compute my candidate "golden"
    # clamp(x[(d0-s0)%N, (d1-s1)%H, d2]) and compare to the actual out
    # (== torch.roll(clamp(x)) == the real golden). Print disagreeing rows.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    HW = H * W
    for off in range(base, N * HW, nprog * BLOCK_SIZE):
        offs = off + tl.arange(0, BLOCK_SIZE)
        mask = offs < N * HW
        d0 = offs // HW
        d1 = (offs % HW) // W
        d2 = offs % W
        s0n = (d0 - s0) % N
        s1h = (d1 - s1) % H
        src = (s0n * H + s1h) * W + d2
        x = tl.load(Xp + src, mask=mask)
        my_golden = tl.where(x > condition, x, condition)
        actual = tl.load(Yp + offs, mask=mask)
        bad = (mask) & (tl.abs(my_golden - actual) > 1e-4)
        if tl.sum(bad.to(tl.int32), axis=0) > 0:
            idx = tl.max(tl.where(bad, offs, 0), axis=0)
            print("DIAG_BAD d0=", d0, "d1=", d1, "d2=", d2, "offs=", offs,
                  "my_golden=", my_golden, "actual=", actual, "badmask=", bad)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        N, H, W = x.shape
        out = torch.roll(torch.where(x > self.condition_tensor, x,
                                     self.condition_tensor),
                         shifts=self.shift, dims=(0, 1))
        s0 = self.shift[0]
        s1 = self.shift[1]
        cond = float(self.condition_tensor)
        BLOCK_SIZE = 1024
        grid = (256,)
        _diag_kernel[grid](x, out, N, H, W, s0, s1, cond, BLOCK_SIZE=BLOCK_SIZE)
        return out
