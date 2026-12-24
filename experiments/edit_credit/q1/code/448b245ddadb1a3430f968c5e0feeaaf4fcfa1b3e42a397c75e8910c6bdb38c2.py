import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    # One program per row. For each row, find the K largest finite values
    # (NaNs treated as -inf so they are never selected, matching the fact
    # that nansum ignores them) and return their sum.
    row = tl.program_id(0)
    base = x_ptr + row * N

    vals = tl.full((K,), float("-inf"), tl.float32)

    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=float("-inf"))
        x = tl.where(tl.math.isnan(x), float("-inf"), x)
        for kk in tl.static_range(K):
            m = tl.max(x)
            vals = tl.where(tl.arange(0, K) == kk, m, vals)
            x = tl.where(x == m, float("-inf"), x)

    s = tl.sum(tl.where(tl.math.isnan(vals), 0.0, vals))
    tl.store(out_ptr + row, s)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        orig_shape = x.shape
        B = orig_shape[0]
        N = int(torch.numel(x)) // B
        x2 = x.reshape(B, N)
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        _topk_nansum_kernel[(B,)](x2, out, N, self.k, BLOCK=1024)
        return out
