import torch
import triton
import triton.language as tl


@triton.jit
def _topk_clip_kernel(X, OUT, IND,
                      K, MINV, MAXV,
                      M, N,
                      BLOCK_K: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    row = X + pid * N

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)

    # load full row values and original column indices
    x = tl.load(row + offs_n)
    idx = offs_n.to(tl.int64)

    # descending top-K: mask out positions already claimed as larger
    top_v = tl.zeros((BLOCK_K,), dtype=x.dtype)
    top_i = tl.zeros((BLOCK_K,), dtype=tl.int64)

    for j in tl.static_range(BLOCK_K):
        col = top_i
        already = (offs_k[None, :] == j) & (col[None, :] == offs_n[:, None])
        # candidate value for slot j: x[n] if not already used by a previous slot
        cand = tl.where(already, float('-inf'), x)
        # pick the largest remaining value
        best_val = tl.max(cand, axis=0)
        # index of that best value (argmax over n); use min index among ties
        best_n = tl.min(tl.where(cand == best_val, offs_n, BLOCK_N), axis=0)
        top_v = tl.where(offs_k == j, best_val, top_v)
        top_i = tl.where(offs_k == j, best_n, top_i)

    # clip values
    top_v = tl.maximum(tl.minimum(top_v, MAXV), MINV)

    out_row = OUT + pid * K
    ind_row = IND + pid * K
    tl.store(out_row + offs_k, top_v)
    tl.store(ind_row + offs_k, top_i)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x2 = x.contiguous()
        M, N = x2.shape
        K = self.k

        out = torch.empty((M, K), dtype=x2.dtype, device=x2.device)
        ind = torch.empty((M, K), dtype=torch.int64, device=x2.device)

        BLOCK_K = triton.next_power_of_2(max(K, 1))
        BLOCK_N = triton.next_power_of_2(max(N, 1))

        grid = (M,)
        _topk_clip_kernel[grid](
            x2, out, ind,
            K, self.min_val, self.max_val,
            M, N,
            BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
        )
        return out, ind
