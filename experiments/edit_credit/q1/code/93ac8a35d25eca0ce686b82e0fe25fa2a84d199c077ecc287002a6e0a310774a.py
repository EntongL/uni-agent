import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_prelu(X_ptr, W_ptr, OUT_ptr,
                         M, N,
                         BM: tl.constexpr, BN: tl.constexpr):
    row_start = tl.program_id(0) * BM
    offs_m = row_start + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N
    in_mask = m_mask[:, None] & n_mask[None, :]

    # pointer arithmetic: X is (M, N) row-major
    x_ptrs = X_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    x_tile = tl.load(x_ptrs, mask=in_mask, other=float('-inf'))

    # softmax over columns (axis=1)
    local_max = tl.max(x_tile, 1)
    shifted = tl.exp(x_tile - local_max[:, None])
    local_sum = tl.sum(shifted, 1)
    sm = shifted / local_sum[:, None]

    # PReLU weights per channel/column
    w_tile = tl.load(W_ptr + offs_n, mask=n_mask, other=0.0)

    # PReLU: x if x>0 else w*x   equivalently: max(0,x) + w*min(0,x)
    res = tl.where(sm > 0, sm, sm * w_tile[None, :])

    out_ptrs = OUT_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptrs, res, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super(ModelNew, self)
        self._nc = num_classes
        self._npf = num_prelu_features
        self.prelu_weight = nn.Parameter(torch.ones(num_prelu_features))

    def forward(self, x):
        M, N = x.shape
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BN = triton.next_power_of_2(N)
        BM = 8
        grid = (triton.cdiv(M, BM),)
        _fused_softmax_prelu[grid](x, self.prelu_weight, y, M, N, BM=BM, BN=BN)
        return y
