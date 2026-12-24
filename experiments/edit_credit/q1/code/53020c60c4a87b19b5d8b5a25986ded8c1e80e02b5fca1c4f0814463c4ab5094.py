import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N

    col_off = tl.arange(0, BLOCK)
    mask = col_off < N

    x = tl.load(base + col_off, mask=mask, other=float("-inf"))
    x = tl.where(tl.math.isnan(x), float("-inf"), x)

    vals = tl.full((K,), float("-inf"), tl.float32)
    for kk in range(0, K):
        m = tl.max(x)
        vals = tl.where(col_off == kk, m, vals)
        x = tl.where(col_off == kk, float("-inf"), x)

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
        BLOCK = triton.next_power_of_2(N)
        _topk_nansum_kernel[(B,)](x2, out, N, self.k, BLOCK=BLOCK)
        return out
