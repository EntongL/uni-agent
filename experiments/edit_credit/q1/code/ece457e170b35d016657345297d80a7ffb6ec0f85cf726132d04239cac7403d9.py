import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(
    x_ptr,
    out_ptr,
    k,
    topk,
    N,
    K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program handles a batch of rows (BLOCK_N) of width N (BLOCK_K).
    # Applies triu(k) masking (masked region -> 0.0, matching torch.triu),
    # then selects the topk largest per row. Values are written in ascending
    # order (index 0 = smallest of the topk) to match the NPU topk layout.
    row0 = tl.program_id(0) * BLOCK_N
    rows = row0 + tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_K)

    row_mask = rows < K
    ptrs = x_ptr + rows[:, None] * N + cols[None, :]
    mask = row_mask[:, None] & (cols[None, :] < N)
    x = tl.load(ptrs, mask=mask, other=0.0)

    # triu with diagonal offset k: keep where col - row >= k, else 0.0
    # (torch.triu fills the masked region with 0.0, not -inf)
    triu_mask = (cols[None, :] - rows[:, None]) >= k
    x = tl.where(triu_mask, x, 0.0)

    # topk selection: repeatedly take argmax, then invalidate that position.
    # The selected values come out in descending order; store them reversed
    # (slot t holds the (topk-1-t)-th largest) to yield an ascending layout.
    out_ptrs = out_ptr + rows[:, None] * K + tl.arange(0, BLOCK_K)[None, :]
    out_mask = row_mask[:, None] & (tl.arange(0, BLOCK_K)[None, :] < K)

    for t in range(topk):
        idx = tl.argmax(x, axis=1)  # [BLOCK_N]
        val = tl.max(x, axis=1)     # [BLOCK_N]
        slot = topk - 1 - t
        tl.store(out_ptrs + slot, val[:, None], mask=out_mask)
        # invalidate the selected column for the next iteration
        x = tl.where(cols[None, :] == idx[:, None], float("-inf"), x)


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super().__init__()
        self.k = k
        self.topk = topk
        self.input_size = input_size
        self.batch_size = batch_size

    def forward(self, x):
        K = x.shape[0]
        N = x.shape[1]
        out = torch.empty_like(x[:, : self.topk])
        BLOCK_N = 8
        BLOCK_K = triton.next_power_of_2(N)
        grid = (triton.cdiv(K, BLOCK_N),)
        _triu_topk_kernel[grid](
            x,
            out,
            self.k,
            self.topk,
            N,
            K,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
