import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(x_ptr, out_ptr, K: tl.constexpr, N: tl.constexpr,
                      MINV: tl.constexpr, MAXV: tl.constexpr):
    # x_ptr -> shape (M, N); out_ptr -> shape (M, K + K):
    #   out[m, 0:K]   = clipped top-K values (descending)
    #   out[m, K:2K]  = indices of those values (descending)
    m = tl.program_id(0)
    base = x_ptr + m * N
    offs_n = tl.arange(0, N)
    row = tl.load(base + offs_n)

    # Greedy selection of the K largest values, tie-broken by smallest index
    # (matches torch.topk: stable, descending).
    v = tl.full((K,), -1e30, tl.float32)
    idx = tl.zeros((K,), tl.int32)
    kkvec = tl.arange(0, K)
    for kk in tl.static_range(K):
        best = tl.max(v)                            # value of the kk-th largest so far
        less = tl.sum(tl.where(row < best, 1, 0))   # count strictly smaller than best
        eq = tl.where(row == best, offs_n, 2147483647)  # index if equal to best else huge
        before = tl.max(tl.where((less == kk) & (eq < best), eq, 2147483647))
        sel = (less == kk) & (eq == before)         # the kk-th rank element (smallest idx)
        pos = tl.max(tl.where(sel, offs_n, 0))
        val = tl.load(base + pos)
        v = tl.where(kkvec == kk, val, v)
        idx = tl.where(kkvec == kk, pos, idx)

    v = tl.minimum(tl.maximum(v, MINV), MAXV)       # clip the top-K values
    out_base = out_ptr + m * (2 * K)
    tl.store(out_base + kkvec, v)
    tl.store(out_base + K + kkvec, idx.to(out_ptr.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        M, N = x.shape
        K = self.k
        out = torch.empty((M, 2 * K), dtype=x.dtype, device=x.device)
        _topk_clip_kernel[(M,)](x, out, K, N, self.min_val, self.max_val)
        clipped_values = out[:, 0:K]
        top_indices = out[:, K:2 * K]
        return clipped_values, top_indices
