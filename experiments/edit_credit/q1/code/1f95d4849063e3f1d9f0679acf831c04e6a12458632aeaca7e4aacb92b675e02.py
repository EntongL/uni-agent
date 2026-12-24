import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(
    X,
    OUT,
    k: tl.constexpr,
    W: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid * N
    offs = tl.arange(0, N)
    mask = offs < N
    x = tl.load(X + row + offs, mask=mask, other=float("-inf"))
    valid = tl.math.isnan(x) == 0
    x = tl.where(valid, x, float("-inf"))
    ksum = tl.zeros((), dtype=x.dtype)
    for i in tl.static_range(k):
        m = tl.max(x, axis=0)
        ksum += m
        x = tl.where(x == m, float("-inf"), x)
    ksum = tl.where(tl.math.isnan(ksum), 0.0, ksum)
    tl.store(OUT + pid, ksum)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        B = x.shape[0]
        W = x.shape[1]
        H = x.shape[2]
        N = W * H
        x2 = x.reshape(B, N)
        out = torch.empty(B, device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _topk_nansum_kernel[(B,)](x2, out, self.k, W, H, N, BLOCK)
        return out
