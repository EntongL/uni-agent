import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, v_ptr, i_ptr,
                      N, K,
                      min_val, max_val,
                      BLOCK_N: tl.constexpr):
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    # topk: returns the K largest values and their indices (descending)
    vals, idx = tl.topk(x, K)
    vals = tl.minimum(tl.maximum(vals, min_val), max_val)
    koffs = tl.arange(0, K)
    tl.store(v_ptr + koffs, vals)
    tl.store(i_ptr + koffs, idx)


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
        _topk_clip_kernel[(1,)](x, vals, idx, N, K,
                                self.min_val, self.max_val,
                                BLOCK_N=BLOCK_N)
        return vals, idx
