import torch
import triton
import triton.language as tl


@triton.jit
def _amax_roll_cat_kernel(x_ptr, out_ptr, M, N,
                          SHIFT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    # Load the row.
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float("-inf"))
    # Per-row maximum -> leading column of the output.
    m = tl.max(vals, axis=0)
    tl.store(out_ptr + row * (N + 1), m)
    # Rolled tensor: out[:, 1+j] = roll(x, SHIFT)[j] = x[(j - SHIFT) % N].
    src = (cols - SHIFT) % N
    rolled = tl.load(x_ptr + row * N + src, mask=mask)
    tl.store(out_ptr + row * (N + 1) + 1 + cols, rolled, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, N + 1), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(N)
        _amax_roll_cat_kernel[(M,)](x, out, M, N, SHIFT=2, BLOCK=BLOCK)
        return out
