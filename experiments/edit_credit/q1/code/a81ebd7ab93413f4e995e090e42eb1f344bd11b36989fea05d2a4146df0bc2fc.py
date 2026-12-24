import torch
import triton
import triton.language as tl


@triton.jit
def _radix_add_sort_kernel(X, OUT, N, scalar, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0) + scalar
    # float32 -> unsigned monotone key (flip sign bit)
    xi = x.to(tl.int32, bitcast=True)
    key = xi ^ ((xi >> 31) | 0x80000000)
    pos = tl.where(mask, offs, 0)
    # LSD radix over 3 bytes (stable), in-register permutation via shifts
    for shift in tl.static_range(0, 24, 8):
        digit = (key >> shift) & 0xFF
        lt = tl.sum(tl.where(digit < 0, 1, 0), 0)
        newpos = lt
        for b in tl.static_range(1, 256):
            cnt = tl.sum(tl.where(digit == b, 1, 0), 0)
            rank = tl.sum(tl.where((digit == b) & (pos < offs), 1, 0), 0)
            newpos = tl.where(digit == b, lt + rank, newpos)
            lt += cnt
        key = tl.sum(tl.where(newpos == offs, key, 0), 0)
        pos = tl.sum(tl.where(newpos == offs, pos, 0), 0)
    val = tl.sum(tl.where(pos == offs, x, 0.0), 0)
    out = tl.where(mask, val, 0.0)
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        if n == 0:
            return x.reshape(-1).clone()
        BLOCK_SIZE = max(16, triton.next_power_of_2(n))
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _radix_add_sort_kernel[grid](x, out, n, self.scalar, BLOCK_SIZE=BLOCK_SIZE)
        return out
