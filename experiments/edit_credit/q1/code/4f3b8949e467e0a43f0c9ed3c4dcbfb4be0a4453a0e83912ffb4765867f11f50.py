import torch
import triton
import triton.language as tl


@triton.jit
def _median_roll_kernel(x_ptr, out_ptr, M, N, shift, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))

    # We need the two middle order statistics.
    # For even N: ranks k-1 and k (0-indexed), k = N//2.
    # For odd N: rank k, k = N//2.
    k = N // 2
    if N % 2 == 0:
        r1 = k - 1
        r2 = k
    else:
        r1 = k
        r2 = k

    # Iteratively extract the minimum r2+1 times, tracking the values at
    # ranks r1 and r2. This avoids any N x N intermediate.
    remaining = mask  # bool mask of elements not yet removed
    val1 = 0.0
    val2 = 0.0
    for i in range(0, r2 + 1):
        cur = tl.min(tl.where(remaining, vals, float('inf')))
        if i == r1:
            val1 = cur
        if i == r2:
            val2 = cur
        # remove one occurrence of cur
        remaining = remaining & (vals != cur)

    med = (val1 + val2) / 2.0

    # roll: out[(row - shift) mod M] = med
    dest_row = (row - shift) % M
    tl.store(out_ptr + dest_row, med)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty(M, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _median_roll_kernel[(M,)](x, out, M, N, self.shift, BLOCK_N=BLOCK_N)
        return out
