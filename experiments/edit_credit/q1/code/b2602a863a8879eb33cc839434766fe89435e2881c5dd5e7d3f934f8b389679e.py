import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(X, OUT,
                        B, F,
                        BLOCK_SIZE: tl.constexpr):
    """Reference: y = torch.stack([expm1(x[j,:]) for j in range(B)]) -> (B, B, F).
    OUT[i, j, f] = expm1(X[j, f]).  Tile over output (i, j) pairs, F cols each."""
    pid = tl.program_id(0)
    n = B * B
    tile_off = tl.arange(0, BLOCK_SIZE)

    # tile_off -> (i, j) row-major over the (B, B) leading dims
    i = tile_off // B
    j = tile_off % B
    mask_b = tile_off < n

    xcols = tl.arange(0, F)
    # gather source X[j, f] for this (i, j) tile row, broadcast to F
    src = j[:, None] * F + xcols[None, :]
    xv = tl.load(X + src, mask=mask_b[:, None], other=0.0)

    LOG2E: tl.constexpr = 1.44269504088896340736
    e = tl.exp2(xv * LOG2E)
    em1 = e - 1.0
    em1 = tl.where(xv < 0, 1.0 / e - 1.0, em1)  # precise + sign guard for x < 0

    dst = i[:, None] * (B * F) + j[:, None] * F + xcols[None, :]
    tl.store(OUT + dst, em1, mask=mask_b[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        out = torch.empty((B, B, F), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(B * B))
        _stack_expm1_kernel[(1,)](x, out, B, F, BLOCK_SIZE=BLOCK_SIZE)
        return out
