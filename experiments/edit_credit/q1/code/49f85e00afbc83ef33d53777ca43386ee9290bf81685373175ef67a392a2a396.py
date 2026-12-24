import torch
import triton
import triton.language as tl


@triton.jit
def _add_sort_kernel(X, Y, scalar, N, BLOCK_SIZE: tl.constexpr):
    # Load the whole flattened tensor into a single program so that we can
    # sort it globally, matching the reference which sorts x.flatten().
    # Lanes beyond N are masked with +inf so they never win the min and never
    # contribute NaNs.
    idx = tl.arange(0, BLOCK_SIZE)
    v = tl.load(X + idx, mask=idx < N, other=float("inf"))
    v = v + scalar

    out_vec = tl.zeros([BLOCK_SIZE], dtype=v.dtype)

    # Global selection sort over the BLOCK_SIZE lanes. For each output
    # position i we pick the minimum of the not-yet-used elements (v == m &
    # ~used) and accumulate it into out_vec[i]. Only tl.min / tl.sum / tl.max
    # reductions are used, so there is no data-dependent swap and the ordering
    # is deterministic. Out-of-range lanes are +inf so they never win.
    for i in tl.range(0, BLOCK_SIZE):
        used = idx < i
        m = tl.min(tl.where(used, float("inf"), v))
        is_sel = (v == m) & (~used)
        pos = tl.max(tl.where(is_sel, idx, 0))
        val = tl.sum(tl.where(is_sel, v, 0.0))
        out_vec = tl.where(idx == i, val, out_vec)
        v = tl.where(idx == pos, float("inf"), v)

    tl.store(Y + idx, out_vec, mask=idx < N)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        # A single program loads and sorts the entire flattened tensor.
        grid = (1,)
        _add_sort_kernel[grid](x, out, self.scalar, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
