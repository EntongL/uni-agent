import torch
import triton
import triton.language as tl


@triton.jit
def _median_roll_kernel(x_ptr, out_ptr, M, N, shift, BLOCK_N: tl.constexpr, MAX_ITER: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))

    k = N // 2
    if N % 2 == 0:
        r1 = k - 1
        r2 = k
    else:
        r1 = k
        r2 = k

    # Iteratively extract minima to reach ranks r1 and r2.
    remaining = mask
    val1 = 0.0
    val2 = 0.0
    for i in tl.range(0, MAX_ITER):
        if i > r2:
            break
        cur = tl.min(tl.where(remaining, vals, float('inf')))
        if i == r1:
            val1 = cur
        if i == r2:
            val2 = cur
        remaining = remaining & (vals != cur)

    med = (val1 + val2) / 2.0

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
        MAX_ITER = triton.next_power_of_2(N) // 2 + 2
        _median_roll_kernel[(M,)](x, out, M, N, self.shift,
                                  BLOCK_N=BLOCK_N, MAX_ITER=MAX_ITER)
        return out
