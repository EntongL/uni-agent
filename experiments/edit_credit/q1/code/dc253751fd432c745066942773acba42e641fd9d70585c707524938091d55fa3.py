import torch
import torch.nn
import triton
import triton.language as tl


_EPS = 1e-8


@triton.jit
def _cosself_sel1_kernel(X, IDX, OUT, R, C, K, eps, BLOCK_K: tl.constexpr):
    # index_select along dim=1 of 2D x (R, C): T[i, k] = x[i, IDX[k]]  (T is (R, K))
    # cosine_similarity(T, T, dim=1) -> out[i] reduces over k in [0, K)
    i = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    idx = tl.load(IDX + offs_k, mask=mask_k, other=0)
    ptrs = X + i * C + idx
    vals = tl.load(ptrs, mask=mask_k, other=0.0)
    vv = vals * vals
    ss = tl.sum(vv, 0)
    n = tl.sqrt(ss)
    denom = n * n
    denom = tl.maximum(denom, eps)
    res = ss / denom
    tl.store(OUT + i, res)


@triton.jit
def _cosself_sel0_kernel(X, IDX, OUT, R, C, K, eps, BLOCK_C: tl.constexpr):
    # index_select along dim=0 of 2D x (R, C): T[k, j] = x[IDX[k], j]  (T is (K, C))
    # cosine_similarity(T, T, dim=1) -> out[k] reduces over j in [0, C)
    k = tl.program_id(0)
    offs_j = tl.arange(0, BLOCK_C)
    mask_j = offs_j < C
    row = tl.load(IDX + k)
    ptrs = X + row * C + offs_j
    vals = tl.load(ptrs, mask=mask_j, other=0.0)
    vv = vals * vals
    ss = tl.sum(vv, 0)
    n = tl.sqrt(ss)
    denom = n * n
    denom = tl.maximum(denom, eps)
    res = ss / denom
    tl.store(OUT + k, res)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, index):
        super().__init__()
        self.index = torch.nn.Parameter(index, requires_grad=False)
        self.dim = dim

    def forward(self, x):
        idx = self.index
        dim = self.dim
        x2 = x
        if x2.dim() != 2:
            # Fallback structural guard; reference operator is defined on 2D index_select.
            x2 = x2.reshape(x2.shape[0], -1) if x2.dim() > 2 else x2
        R = x2.shape[0]
        C = x2.shape[1]
        K = idx.shape[0]
        eps = _EPS
        xflat = x2.contiguous()
        if (dim % 2) == 1:
            # selecting along the last (column) dim -> out over rows R
            out = torch.empty((R,), device=x2.device, dtype=x2.dtype)
            BLOCK_K = max(16, triton.next_power_of_2(int(K)))
            _cosself_sel1_kernel[(R,)](xflat, idx, out, R, C, K, eps, BLOCK_K=BLOCK_K)
        else:
            # selecting along the row dim -> out over K selected rows
            out = torch.empty((K,), device=x2.device, dtype=x2.dtype)
            BLOCK_C = max(16, triton.next_power_of_2(int(C)))
            _cosself_sel0_kernel[(K,)](xflat, idx, out, R, C, K, eps, BLOCK_C=BLOCK_C)
        return out
