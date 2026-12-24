import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # Load the whole row as a block (N is a multiple of BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(base + cols, mask=mask, other=float('-inf'))
    # Replace NaN with -inf so they are never selected as top-k
    vals = tl.where(tl.isnan(vals), float('-inf'), vals)
    # Iteratively extract top-K values
    total = tl.zeros((), dtype=tl.float32)
    for _ in tl.range(0, K):
        m = tl.max(vals)
        total += m
        # Remove the max element (set to -inf)
        vals = tl.where(vals == m, float('-inf'), vals)
    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
        N = x.shape[1] * x.shape[2]
        # N = width * height = 128 * 128 = 16384
        BLOCK_N = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _topk_nansum_kernel[grid](x, out, N, self.k, BLOCK_N=BLOCK_N, BLOCK_K=triton.next_power_of_2(self.k))
        return out
