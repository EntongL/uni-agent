import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(x_ptr, w_ptr, out_ptr,
                       M, K, N,
                       BM: tl.constexpr, K_BLOCK: tl.constexpr, N_BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    m_mask = rm < M

    acc = tl.zeros((BM, N_BLOCK), tl.float32)
    for kb in range(0, K, K_BLOCK):
        rk = kb + tl.arange(0, K_BLOCK)
        x_tile = tl.load(x_ptr + rm[:, None] * K + rk[None, :],
                         mask=m_mask[:, None], other=0.0)
        rn = tl.arange(0, N_BLOCK)
        w_tile = tl.load(w_ptr + rk[:, None] * N + rn[None, :])
        acc += tl.dot(x_tile, w_tile)

    row_min = tl.minimum(tl.full((BM,), float("inf"), tl.float32), tl.min(acc, 1))
    tl.store(out_ptr + rm, row_min.to(out_ptr.dtype.element_ty), mask=m_mask)


def _pow2(x):
    n = 1
    while n < x:
        n = n << 1
    return n


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(in_features, out_features))

    def forward(self, x):
        x = x.contiguous()
        weight = self.weight.contiguous()
        M, K = x.shape
        N = self.out_features

        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        N_BLOCK = _pow2(N)
        K_BLOCK = _pow2(K)
        BM = 16
        grid = ((M + BM - 1) // BM,)
        _matmul_min_kernel[grid](
            x, weight, out,
            M, K, N,
            BM=BM, K_BLOCK=K_BLOCK, N_BLOCK=N_BLOCK,
        )
        return out
