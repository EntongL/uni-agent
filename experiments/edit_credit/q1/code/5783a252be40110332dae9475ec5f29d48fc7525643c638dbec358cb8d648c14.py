import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, v_ptr, i_ptr,
                      N,
                      min_val, max_val,
                      K: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    # 1-D top-k (largest) via iterative argmax over a single program.
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))

    for kk in tl.static_range(K):
        am = tl.argmax(x, axis=0)            # leftmost max index (matches torch.topk)
        amax = tl.max(x, axis=0)
        v = tl.minimum(tl.maximum(amax, min_val), max_val)   # clip
        one = tl.arange(0, 1)
        tl.store(v_ptr + kk * one, v)
        tl.store(i_ptr + kk * one, am)
        x = tl.where(offs == am, float('-inf'), x)          # remove chosen element


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        N = x.numel()
        K = self.k
        vals = torch.empty((K,), device=x.device, dtype=x.dtype)
        idx = torch.empty((K,), device=x.device, dtype=torch.int64)
        BLOCK_N = triton.next_power_of_2(N)
        _topk_clip_kernel[(1,)](x, vals, idx, N,
                                self.min_val, self.max_val,
                                K=K, BLOCK_N=BLOCK_N)
        return vals, idx
