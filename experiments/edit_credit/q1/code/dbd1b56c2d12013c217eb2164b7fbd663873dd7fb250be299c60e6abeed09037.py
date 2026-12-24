import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_mask_kernel(
    x_ptr,
    m_ptr,
    k,
    N,
    total,
    BLOCK: tl.constexpr,
):
    # Elementwise over the flattened [batch, N] buffer.
    # m = where(col >= k, x, -inf). A fixed grid loops tiles with
    # tl.num_programs(0).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    base = pid * BLOCK
    for start in range(base, total, step):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < total
        col = idx % N
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0)
        out = tl.where(col >= k, xv, float("-inf"))
        tl.store(m_ptr + idx, out, mask=mask)


@triton.jit
def _topk_kernel(
    m_ptr,
    out_ptr,
    topk,
    N,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program per row. Repeatedly select the largest remaining value
    # (masked argmax), producing descending order.
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_N)
    mrow = tl.load(m_ptr + row * N + col)

    acc = tl.zeros([BLOCK_K], dtype=mrow.dtype)
    for kk in range(0, topk):
        cur = tl.max(mrow)
        acc = tl.where(tl.arange(0, BLOCK_K) == kk, cur, acc)
        mrow = tl.where(mrow == cur, float("-inf"), mrow)

    ocol = tl.arange(0, BLOCK_K)
    tl.store(out_ptr + row * topk + ocol, acc, mask=ocol < topk)


def _triu_topk(x, k, topk):
    batch_size, N = x.shape
    m = torch.empty((batch_size, N), dtype=x.dtype, device=x.device)
    out = torch.empty((batch_size, topk), dtype=x.dtype, device=x.device)

    BLOCK = 256
    total = batch_size * N
    grid = (256,)
    _triu_mask_kernel[grid](x, m, k, N, total, BLOCK=BLOCK)

    BLOCK_N = triton.next_power_of_2(max(N, 1))
    BLOCK_K = triton.next_power_of_2(max(topk, 1))
    _topk_kernel[(batch_size,)](m, out, topk, N, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    return out


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super(ModelNew, self).__init__()
        self.k = int(k)
        self.topk = int(topk)
        self.batch_size = int(batch_size)

    def forward(self, x):
        return _triu_topk(x, self.k, self.topk)
