import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(
    x_ptr,
    val_ptr,
    idx_ptr,
    n_rows,
    n_cols,
    k,
    min_val,
    max_val,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0)
    base = r * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf"))

    best_val = float("-inf")
    best_idx = n_cols
    for _ in range(k):
        is_cand = mask & (best_val != float("-inf")) & (x > best_val)
        cand_idx = tl.where(is_cand, offs, n_cols)
        m = tl.min(cand_idx)
        mv = tl.sum(tl.where(cand_idx == m, x, 0.0))
        best_val = mv
        best_idx = m
        mask = mask & (offs != m)

    cv = tl.maximum(best_val, min_val)
    cv = tl.minimum(cv, max_val)
    tl.store(val_ptr + r * k, cv)
    tl.store(idx_ptr + r * k, best_idx.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        k = self.k
        x2 = x.reshape(-1, x.shape[-1])
        n_rows, n_cols = x2.shape
        val = torch.empty((n_rows, k), dtype=x2.dtype, device=x2.device)
        idx = torch.empty((n_rows, k), dtype=torch.int64, device=x2.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(n_cols))
        grid = (n_rows,)
        _topk_clip_kernel[grid](x2, val, idx, n_rows, n_cols, k, self.min_val, self.max_val, BLOCK_SIZE=BLOCK_SIZE)
        return idx.reshape(-1), val.reshape(-1)
