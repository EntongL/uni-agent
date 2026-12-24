import torch
import triton
import triton.language as tl


@triton.jit
def _tril_sign_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # each program handles one batch element of an NxN matrix
    batch = tl.program_id(0)
    base = x_ptr + batch * N * N
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    # load full NxN tile (N <= BLOCK)
    mask = (rows[:, None] < N) & (cols[None, :] < N)
    vals = tl.load(base + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    # tril: keep lower triangle (row >= col)
    tril_mask = rows[:, None] >= cols[None, :]
    vals = tl.where(tril_mask & mask, vals, 0.0)
    # sign
    result = tl.sign(vals)
    out_base = out_ptr + batch * N * N
    tl.store(out_base + rows[:, None] * N + cols[None, :], result, mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        shape = x.shape
        # expect (batch, N, N)
        batch = shape[0]
        N = shape[1]
        BLOCK = _next_pow2(N)
        grid = (batch,)
        _tril_sign_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
