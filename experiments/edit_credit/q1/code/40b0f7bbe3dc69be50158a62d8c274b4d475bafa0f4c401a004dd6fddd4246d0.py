import torch
import triton
import triton.language as tl


@triton.jit
def _cosine_gather_dim1_kernel(X, IDX, OUT, M, N, K, eps, BLOCK_K: tl.constexpr):
    # x is (M, N). index is (K,). out is (M,).
    # For each row i, gather x[i, index[k]] for k in [0,K).
    # cosine_similarity(t, t, dim=1) over the K gathered values = 1.0 for nonzero rows.
    pid = tl.program_id(0)  # row i
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    idx = tl.load(IDX + offs_k, mask=mask_k, other=0)
    # gather x[pid, idx]
    ptrs = X + pid * N + idx
    vals = tl.load(ptrs, mask=mask_k, other=0.0)
    sq = vals * vals
    sum_sq = tl.sum(tl.where(mask_k, sq, 0.0))
    norm = tl.sqrt(sum_sq)
    clamped = tl.maximum(norm, eps)
    out = sum_sq / (clamped * clamped)
    tl.store(OUT + pid, out)


@triton.jit
def _cosine_gather_dim0_kernel(X, IDX, OUT, M, N, K, eps, BLOCK_N: tl.constexpr):
    # x is (M, N). index is (K,). index_select(x, 0, index) -> (K, N).
    # cosine_similarity(dim=1) over full row -> out is (K,).
    pid = tl.program_id(0)  # position k in [0,K)
    row = tl.load(IDX + pid)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    base = X + row * N
    vals = tl.load(base + offs_n, mask=mask_n, other=0.0)
    sq = vals * vals
    sum_sq = tl.sum(tl.where(mask_n, sq, 0.0))
    norm = tl.sqrt(sum_sq)
    clamped = tl.maximum(norm, eps)
    out = sum_sq / (clamped * clamped)
    tl.store(OUT + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        idx = self.index
        idx_c = idx.contiguous()
        M, N = x.shape[0], x.shape[1]
        K = idx_c.shape[0]
        eps = 1e-8
        dev = x.device
        out_dtype = x.dtype
        if self.dim == 1:
            out = torch.empty((M,), device=dev, dtype=out_dtype)
            BLOCK_K = triton.next_power_of_2(max(1, K))
            _cosine_gather_dim1_kernel[(M,)](
                x, idx_c, out, M, N, K, eps, BLOCK_K=BLOCK_K
            )
        else:
            out = torch.empty((K,), device=dev, dtype=out_dtype)
            BLOCK_N = triton.next_power_of_2(max(1, N))
            _cosine_gather_dim0_kernel[(K,)](
                x, idx_c, out, M, N, K, eps, BLOCK_N=BLOCK_N
            )
        return out
