import torch
import triton
import triton.language as tl


@triton.jit
def _cos_topk_kernel(X, OUT, DIM, K: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < DIM
    ptrs = X + row * DIM + offs
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    c = tl.cos(x)
    c = tl.where(mask, c, float('-inf'))
    kidx = tl.arange(0, K)
    vals = tl.zeros((K,), dtype=c.dtype)
    for k in tl.static_range(K):
        m = tl.max(c, axis=0)
        vals = tl.where(kidx == k, m, vals)
        pos = tl.argmax(c, axis=0)
        c = tl.where(offs == pos, float('-inf'), c)
    # sort vals descending (stable) via static insertion sort
    for i in tl.static_range(1, K):
        key = tl.sum(tl.where(kidx == i, vals, 0.0), axis=0)
        for j in tl.static_range(i):
            vj = tl.sum(tl.where(kidx == j, vals, 0.0), axis=0)
            if vj < key:
                vals = tl.where(kidx == j, key, vals)
                vals = tl.where(kidx == i, vj, vals)
                key = vj
    out_ptrs = OUT + row * K + kidx
    tl.store(out_ptrs, vals)


class ModelNew(torch.nn.Module):
    def __init__(self, topk_k: int, topk_dim: int):
        super(ModelNew, self).__init__()
        self.topk_k = topk_k
        self.topk_dim = topk_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        K = self.topk_k
        DIM = self.topk_dim
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _cos_topk_kernel[(M,)](x, out, N, K, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [5, 1]
