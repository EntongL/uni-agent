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

    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x = tl.load(row + offs_n, mask=(offs_n < N), other=float('-inf'))

    # Greedy descending selection: for each of the K slots, pick the largest
    # remaining value and remember its original column index.
    used = tl.zeros((BLOCK_N,), dtype=tl.int1)
    top_v = tl.zeros((BLOCK_K,), dtype=x.dtype)
    top_i = tl.zeros((BLOCK_K,), dtype=tl.int64)

    for j in tl.static_range(BLOCK_K):
        c = tl.where(used, float('-inf'), x)
        bv = tl.max(c, axis=0)
        bi = tl.min(tl.where(c == bv, offs_n, BLOCK_N), axis=0)
        used = used | (offs_n == bi)
        top_v = tl.where(offs_k == j, bv, top_v)
        top_i = tl.where(offs_k == j, bi.to(tl.int64), top_i)

    top_v = tl.maximum(tl.minimum(top_v, MAXV), MINV)

    tl.store(OUT + pid * K + offs_k, top_v, mask=(offs_k < K))
    tl.store(IND + pid * K + offs_k, top_i, mask=(offs_k < K))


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
