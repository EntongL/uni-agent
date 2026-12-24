import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + (b * C + c) * H * W
    maxv = tl.full([1], float('-inf'), dtype=tl.float32)
    for h in range(H):
        row = base + h * W
        w = tl.arange(0, BLOCK_W)
        v = tl.load(row + w)
        maxv = tl.maximum(maxv, tl.max(v))
    tl.store(out_ptr + (b * C + c), maxv)


@triton.jit
def _einsum_kernel(
    m_ptr, out_ptr,
    B, C, H, W,
    BLOCK_B: tl.constexpr,
):
    # out[k][j] = sum_b m[b][k][j]
    k = tl.program_id(0)
    j = tl.program_id(1)
    acc = tl.zeros([BLOCK_B], dtype=tl.float32)
    for b0 in range(0, B, BLOCK_B):
        b = b0 + tl.arange(0, BLOCK_B)
        v = tl.load(m_ptr + (b * C + k) * H + j)
        acc += v
    tl.store(out_ptr + k * W + j, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        m = torch.empty((B, C, H), dtype=x.dtype, device=x.device)
        out = torch.empty((C, W), dtype=x.dtype, device=x.device)

        BLOCK_W = triton.next_power_of_2(W)
        _max_reduce_kernel[(B, C)](x, m, B, C, H, W, BLOCK_W=BLOCK_W)

        BLOCK_B = 16
        _einsum_kernel[(C, W)](m, out, B, C, H, W, BLOCK_B=BLOCK_B)
        return out
