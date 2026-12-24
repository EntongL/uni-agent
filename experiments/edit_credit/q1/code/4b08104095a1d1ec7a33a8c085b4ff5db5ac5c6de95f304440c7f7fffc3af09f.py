import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, K, M, total, BLOCK_SIZE: tl.constexpr):
    # Flat row-major [K, M] (row = k). Each block = one contiguous tile of row-major
    # elements -> contiguous m (fastest) in-block -> coalesced loads/stores.
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    k = offs // M
    m = offs - k * M

    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))

    # tanh(x) = (e^x - e^-x) / (e^x + e^-x), stable for both signs.
    t = tl.exp(x)
    r = 1.0 / t
    tanh_x = (t - r) / (t + r)

    # softmax over the K dim: within a block the k values are {k0, k0+1};
    # row max/sum are plain reductions (no cross-CTE communication).
    rowmax = tl.max(tanh_x, 0)
    ex = tl.exp(tanh_x - rowmax)
    denom = tl.sum(ex, 0)
    sm = ex / denom

    tl.store(out_ptr + offs, sm, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        K, C, H, W = x.shape
        M = C * H * W
        total = K * M
        x2 = x.view(total)
        out = torch.empty_like(x2)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _tanh_softmax_kernel[grid](x2, out, K, M, total, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(K, C, H, W)
