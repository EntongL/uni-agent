import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(
    x_ptr,
    out_val_ptr,
    out_idx_ptr,
    C,
    K,
    MIN_VAL,
    MAX_VAL,
    BLOCK_C: tl.constexpr,
    MAX_K: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * C

    col_mask = tl.arange(0, BLOCK_C) < C
    x = tl.load(base + tl.arange(0, BLOCK_C), mask=col_mask, other=float('-inf'))
    idx = tl.arange(0, BLOCK_C)

    out_base = out_val_ptr + row * K
    idx_base = out_idx_ptr + row * K

    for j in tl.static_range(MAX_K):
        vj = tl.max(x, axis=0)
        is_max = (x == vj) & col_mask
        best = tl.min(tl.where(is_max, idx, BLOCK_C), axis=0)
        clip_lo = tl.maximum(vj, MIN_VAL)
        clip_hi = tl.minimum(clip_lo, MAX_VAL)
        tl.store(out_base + j, clip_hi, mask=(j < K))
        tl.store(idx_base + j, best, mask=(j < K))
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
            C = x.shape[0]
            view = x.view(1, C)
            single = True
        else:
            R, C = x.shape[-2], x.shape[-1]
            view = x.view(-1, C)
            single = False
        R = view.shape[0]

        K = self.k
        out_val = torch.empty((R, K), dtype=x.dtype, device=x.device)
        out_idx = torch.empty((R, K), dtype=torch.int64, device=x.device)

        _c = C if C > 1 else 1
        _k = K if K > 1 else 1
        BLOCK_C = triton.next_power_of_2(_c)
        MAX_K = triton.next_power_of_2(_k)
        grid = (R,)
        _topk_clip_kernel[grid](
            view, out_val, out_idx,
            C, K,
            self.min_val, self.max_val,
            BLOCK_C=BLOCK_C, MAX_K=MAX_K,
        )

        if single:
            return out_val.view(-1), out_idx.view(-1)
        return out_val, out_idx
