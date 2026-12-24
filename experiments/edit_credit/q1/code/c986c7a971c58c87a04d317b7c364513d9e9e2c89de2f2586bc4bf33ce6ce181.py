import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(
    x_ptr,
    val_ptr,
    idx_ptr,
    total,
    k,
    min_val,
    max_val,
    BLOCK_SIZE: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))

    best_val = float("-inf")
    best_idx = total
    for _ in range(k):
        is_cand = mask & (best_val != float("-inf")) & (x > best_val)
        cand_idx = tl.where(is_cand, offs, total)
        m = tl.min(cand_idx)
        mv = tl.sum(tl.where(cand_idx == m, x, 0.0))
        best_val = mv
        best_idx = m
        mask = mask & (offs != m)

    cv = tl.maximum(best_val, min_val)
    cv = tl.minimum(cv, max_val)
    tl.store(val_ptr + base, cv)
    tl.store(idx_ptr + base, best_idx.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        k = self.k
        flat = x.reshape(-1)
        total = flat.numel()
        val = torch.empty((k,), dtype=flat.dtype, device=flat.device)
        idx = torch.empty((k,), dtype=torch.int64, device=flat.device)
        BLOCK_SIZE = max(16, triton.next_power_of_2(k))
        grid = (k,)
        _topk_clip_kernel[grid](flat, val, idx, total, k, self.min_val, self.max_val, BLOCK_SIZE=BLOCK_SIZE)
        return val, idx
