import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(Xp, Yp, N, H: tl.constexpr, W: tl.constexpr, s0, s1,
                       condition, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each program loops over its strided tiles
    # via tl.num_programs(0) so the whole tensor is covered.
    # H and W are constexpr so the // / % index math is exact (the runtime
    # non-power-of-two division was mis-indexing the batch/height dims).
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
        # out[d0,d1,d2] = clamp(x[(d0-s0)%N, (d1-s1)%H, d2])
        # (matches torch.roll(clamp(x), shifts=(s0,s1), dims=(0,1)))
        s0n = (d0 - s0) % N
        s1h = (d1 - s1) % H
        src = (s0n * H + s1h) * W + d2
        x = tl.load(Xp + src, mask=mask)
        y = tl.where(x > condition, x, condition)
        tl.store(Yp + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        N, H, W = x.shape
        out = torch.empty_like(x)
        s0 = self.shift[0]
        s1 = self.shift[1]
        cond = float(self.condition_tensor)
        BLOCK_SIZE = 1024
        grid = (256,)  # fixed 256 programs, loop tiles via tl.num_programs(0)
        _where_roll_kernel[grid](
            x, out, N, H, W, s0, s1, cond, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
