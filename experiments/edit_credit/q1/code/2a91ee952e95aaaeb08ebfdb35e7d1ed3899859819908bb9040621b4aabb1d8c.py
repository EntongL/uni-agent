import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, v_ptr, i_ptr,
                      R, C,
                      min_val, max_val,
                      K: tl.constexpr,
                      BLOCK_C: tl.constexpr):
    # Per-row top-k (largest) over the last dim via iterative argmax.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    x = tl.load(x_ptr + row * C + offs, mask=mask, other=float('-inf'))

    for kk in tl.static_range(K):
        am = tl.argmax(x, axis=0)            # leftmost max index (matches torch.topk)
        amax = tl.max(x, axis=0)
        v = tl.minimum(tl.maximum(amax, min_val), max_val)   # clip
        one = tl.arange(0, 1)
        tl.store(v_ptr + row * K + kk * one, v)
        tl.store(i_ptr + row * K + kk * one, am)
        x = tl.where(offs == am, float('-inf'), x)          # remove chosen element


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        R, C = x.shape
        K = self.k
        vals = torch.empty((R, K), device=x.device, dtype=x.dtype)
        idx = torch.empty((R, K), device=x.device, dtype=torch.int64)
        BLOCK_C = triton.next_power_of_2(C)
        _topk_clip_kernel[(R,)](x, vals, idx, R, C,
                                self.min_val, self.max_val,
                                K=K, BLOCK_C=BLOCK_C)
        return vals, idx
