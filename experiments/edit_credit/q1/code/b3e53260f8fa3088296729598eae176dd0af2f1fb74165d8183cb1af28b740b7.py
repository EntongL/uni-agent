import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    x_ptr,
    y_ptr,
    N,        # number of columns (input_size)
    K,        # triu diagonal offset
    TOPK,     # number of values to select
    sx_b,     # input row stride (elements)
    sy_b,     # output row stride (elements)
    BLOCK: tl.constexpr,
):
    # One program handles a single batch row (one input vector of length N).
    row = tl.program_id(0)

    col = tl.arange(0, BLOCK)
    col_mask = col < N
    # triu(x, K): keep columns j where j >= K (row index is 0)
    valid = (col >= K) & col_mask
    neg = float("-inf")

    base_in = x_ptr + row * sx_b
    base_out = y_ptr + row * sy_b

    # working copy of the masked row; selected entries are zeroed out
    cur = tl.load(base_in + col, mask=valid, other=neg)

    for t in range(0, TOPK):
        m = tl.max(cur, axis=0)
        tl.store(base_out + t, m)
        # index of the FIRST occurrence of the current maximum (stable argmax),
        # so duplicates are handled exactly like torch.topk.
        eq = (cur == m) & valid
        before = tl.cumsum(eq.to(tl.int32), axis=0)
        first_idx = tl.sum(tl.where(before == 1, col, 0), axis=0)
        # remove exactly the chosen column
        cur = tl.where(col == first_idx, neg, cur)


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super().__init__()
        self.input_size = input_size
        self.k = k
        self.topk = topk
        self.batch_size = batch_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        y = torch.empty((batch_size, self.topk), device=x.device, dtype=x.dtype)

        N = self.input_size
        BLOCK = triton.next_power_of_2(N)

        sx_b, _ = x.stride()
        sy_b, _ = y.stride()

        grid = (batch_size,)
        _triu_topk_kernel[grid](
            x, y,
            N,
            self.k,
            self.topk,
            sx_b,
            sy_b,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return y
