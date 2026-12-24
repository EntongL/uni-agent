import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clamp_min_kernel(x_ptr, out_ptr, k, min_val, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # find top-k values via iterative max
    # keep a running copy of the row
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))
    for _ in range(k):
        m = tl.max(vals)
        # store clamped
        tl.store(out_ptr + row * k + _, tl.maximum(m, min_val))
        # remove the max element (set to -inf at its position)
        # find first index where vals == m
        idx = tl.min(tl.where(vals == m, cols, N))
        vals = tl.where(cols == idx, float('-inf'), vals)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        rows, N = x.shape
        out = torch.empty((rows, self.k), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _topk_clamp_min_kernel[(rows,)](x, out, self.k, self.min_val, N, BLOCK_N=BLOCK_N)
        return out
