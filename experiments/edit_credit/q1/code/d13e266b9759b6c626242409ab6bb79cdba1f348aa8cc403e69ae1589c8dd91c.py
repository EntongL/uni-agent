import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(x_ptr, out_ptr, N, W, H, K,
                        BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < (W * H)
    base = x_ptr + row * (W * H)
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    valid = tl.isfinite(x)

    # Top-K largest among finite values. NaNs are treated as -inf (excluded),
    # matching torch.topk which sorts NaNs to the end and drops them.
    for _ in tl.static_range(K):
        m = tl.max(tl.where(valid, x, float("-inf")))
        idx = tl.argmax(tl.where(valid, x, float("-inf")), 0)
        x = tl.where(offs == idx, float("-inf"), x)
        out = out_ptr + row
        tl.atomic_add(out, m)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super().__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        W = x.shape[1]
        H = x.shape[2]
        total = W * H
        BLOCK = triton.next_power_of_2(total)
        out = torch.zeros(N, device=x.device, dtype=x.dtype)
        _topk_nansum_kernel[(N,)](x, out, N, W, H, self.k, BLOCK=BLOCK)
        return out
