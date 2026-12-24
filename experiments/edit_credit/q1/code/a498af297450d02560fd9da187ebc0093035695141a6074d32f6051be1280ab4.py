import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(
    x_ptr,
    out_vals_ptr,
    out_idx_ptr,
    n,
    min_val,
    max_val,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x is a 1D tensor of length n. We select the K largest values
    # (torch.topk default, sorted descending) via iterative max-extraction.
    # For each selection r in [0, K):
    #   find the global max among elements not already selected.
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))

    for r in tl.static_range(K):
        # mask out positions already chosen in earlier passes
        for c in tl.static_range(K):
            if c < r:
                ci = tl.load(out_idx_ptr + c)
                is_chosen = offs == ci
                x = tl.where(is_chosen, float("-inf"), x)
        cand_val = tl.max(x, axis=0)
        cand_idx = tl.argmax(x, axis=0)
        clipped = tl.minimum(tl.maximum(cand_val, min_val), max_val)
        tl.store(out_vals_ptr + r, clipped)
        tl.store(out_idx_ptr + r, cand_idx)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        n = x.numel()
        out_vals = torch.empty((self.k,), dtype=x.dtype, device=x.device)
        out_idx = torch.empty((self.k,), dtype=torch.int64, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(n, 1))
        _topk_clip_kernel[(1,)](
            x,
            out_vals,
            out_idx,
            n,
            self.min_val,
            self.max_val,
            K=self.k,
            BLOCK_N=BLOCK_N,
        )
        return out_vals, out_idx
