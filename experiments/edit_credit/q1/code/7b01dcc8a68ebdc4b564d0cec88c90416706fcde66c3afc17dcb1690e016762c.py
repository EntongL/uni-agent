import torch
import triton
import triton.language as tl


@triton.jit
def _global_topk_kernel(
    x_ptr,
    out_ptr,
    n,
    min_val,
    max_val,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x is a 1D (flattened) tensor of length n. Compute the K largest
    # values (torch.topk default: descending) via iterative max-extraction,
    # then clip each selected value into [min_val, max_val].
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    for kk in tl.static_range(K):
        cand_val = tl.max(x, axis=0)
        cand_idx = tl.argmax(x, axis=0)
        x = tl.where(offs == cand_idx, float("-inf"), x)
        clipped = tl.minimum(tl.maximum(cand_val, min_val), max_val)
        tl.store(out_ptr + kk, clipped)


@triton.jit
def _row_topk_idx_kernel(
    x_ptr,
    out_ptr,
    cols,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # x is a 2D tensor of shape [n_rows, cols] (contiguous). For each row,
    # compute the indices of the K largest values (torch.topk(x, k) along the
    # last dim, descending), stored column-major at out[r * K + kk].
    row = tl.program_id(0)
    base = x_ptr + row * cols
    offs = tl.arange(0, BLOCK_C)
    mask = offs < cols
    x = tl.load(base + offs, mask=mask, other=float("-inf"))
    for kk in tl.static_range(K):
        cand_idx = tl.argmax(x, axis=0)
        x = tl.where(offs == cand_idx, float("-inf"), x)
        tl.store(out_ptr + row * K + kk, cand_idx)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        k = self.k
        device = x.device

        # top_values / clipped_values: global top-k over the flattened tensor,
        # shape [k] (matches torch.topk(x, k) with the default dim=None).
        flat = x.reshape(-1)
        n = flat.numel()
        clipped_values = torch.empty((k,), dtype=x.dtype, device=device)
        BLOCK_N = triton.next_power_of_2(n)
        _global_topk_kernel[(1,)](
            flat,
            clipped_values,
            n,
            self.min_val,
            self.max_val,
            K=k,
            BLOCK_N=BLOCK_N,
        )

        # top_indices: per-row top-k indices along the last dim,
        # shape [k] (matches torch.topk(x, k) on a 2D tensor).
        if x.dim() >= 2:
            cols = x.shape[-1]
            n_rows = x.numel() // cols
            top_indices = torch.empty((k,), dtype=torch.int64, device=device)
            BLOCK_C = triton.next_power_of_2(cols)
            _row_topk_idx_kernel[(n_rows,)](
                x,
                top_indices,
                cols,
                K=k,
                BLOCK_C=BLOCK_C,
            )
        else:
            top_indices = torch.empty((k,), dtype=torch.int64, device=device)
            BLOCK_C = triton.next_power_of_2(n)
            _row_topk_idx_kernel[(1,)](
                x,
                top_indices,
                n,
                K=k,
                BLOCK_C=BLOCK_C,
            )

        return clipped_values, top_indices
