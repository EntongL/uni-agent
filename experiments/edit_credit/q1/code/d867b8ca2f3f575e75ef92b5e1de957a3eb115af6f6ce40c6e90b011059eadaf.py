import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    # Load the entire row into registers
    idx = tl.arange(0, BLOCK)
    mask = idx < N
    v = tl.load(base + idx, mask=mask, other=float('-inf'))
    # Replace NaN with -inf so they are never selected
    v = tl.where(tl.isnan(v), float('-inf'), v)

    # Find top-K by iteratively extracting the max
    total = tl.zeros((1,), dtype=tl.float32)
    for i in tl.range(0, K):
        m = tl.max(v)
        total += m
        # Zero out one occurrence of the max to exclude it next iteration
        is_max = (v == m)
        cumcount = tl.cumsum(is_max.to(tl.int32), axis=0)
        first_max = is_max & (cumcount == 1)
        v = tl.where(first_max, float('-inf'), v)

    tl.store(out_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        n = x.shape[1] * x.shape[2]
        out = torch.empty(batch_size, dtype=torch.float32, device=x.device)
        _topk_nansum_kernel[(batch_size,)](
            x, out, n, self.k,
            BLOCK=16384,
        )
        return out
