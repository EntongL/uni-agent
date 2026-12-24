import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(
    x_ptr,
    out_val_ptr,
    out_idx_ptr,
    R, C,
    K,
    MIN_VAL,
    MAX_VAL,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * C

    col_mask = tl.arange(0, BLOCK_C) < C
    x = tl.load(base + tl.arange(0, BLOCK_C), mask=col_mask, other=float('-inf'))
    idx = tl.arange(0, BLOCK_C)

    out_base = out_val_ptr + row * K
    idx_base = out_idx_ptr + row * K

    kk = tl.arange(0, BLOCK_K)
    kk_mask = kk < K
    kvals = tl.full((BLOCK_K,), float('-inf'), tl.float32)
    kidx = tl.zeros((BLOCK_K,), tl.int32)

    for j in tl.static_range(K):
        # value at slot j = max over the whole candidate set
        vj = tl.max(tl.where(kk_mask, x, float('-inf')), axis=0)
        # index of the (j-th) largest element, stable: smallest col index among maxes
        is_max = (x == vj) & col_mask
        best = tl.min(tl.where(is_max, idx, BLOCK_C), axis=0)
        # store clipped value and index
        clip_lo = tl.maximum(vj, MIN_VAL)
        clip_hi = tl.minimum(clip_lo, MAX_VAL)
        tl.store(out_base + j, clip_hi)
        tl.store(idx_base + j, best)
        # remove this chosen element so next iteration picks the next largest
        x = tl.where(idx == best, float('-inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        if x.dim() == 1:
            R, C = 1, x.shape[0]
            view = x.view(1, C)
        else:
            R, C = x.shape[-2], x.shape[-1]
            view = x.view(-1, C)
        R = view.shape[0]
        C = view.shape[1]

        K = self.k
        out_val = torch.empty((R, K), dtype=x.dtype, device=x.device)
        out_idx = torch.empty((R, K), dtype=torch.int64, device=x.device)

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        BLOCK_K = triton.next_power_of_2(max(K, 1))
        grid = (R,)
        _topk_clip_kernel[grid](
            view, out_val, out_idx,
            R, C, K,
            self.min_val, self.max_val,
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K,
        )

        if x.dim() == 1:
            return out_val.view(-1), out_idx.view(-1)
        return out_val, out_idx
