import torch
import triton
import triton.language as tl


@triton.jit
def _cos_topk_kernel(X, OUT, K, DIM, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < DIM
    # pointer arithmetic: X[r, c]
    ptrs = X + row * DIM + offs
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    c = tl.cos(x)
    c = tl.where(mask, c, float('-inf'))
    kidx = tl.arange(0, K)
    out_ptrs = OUT + row * K + kidx
    for k in tl.static_range(K):
        m = tl.max(c, axis=0)
        tl.store(out_ptrs + k, m)
        # zero out one occurrence of the max (the first argmax position)
        pos = tl.argmax(c, axis=0)
        c = tl.where(offs == pos, float('-inf'), c)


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
        _cos_topk_kernel[(M,)](x, out, K, N, BLOCK_N=BLOCK_N)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [5, 1]
