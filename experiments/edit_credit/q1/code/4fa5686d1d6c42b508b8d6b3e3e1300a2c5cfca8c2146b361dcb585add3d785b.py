import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_linear_expm1(X, W, Bias, Out, N_ROWS, K: tl.constexpr, BM: tl.constexpr):
    row0 = tl.program_id(0) * BM
    rows = row0 + tl.arange(0, BM)
    cols = tl.arange(0, K)
    row_mask = rows < N_ROWS
    # Load X tile: (BM, K)
    a = tl.load(X + rows[:, None] * K + cols[None, :], mask=row_mask[:, None], other=0.0)
    # W is (out_features, in_features) = (K, K). y[i, j] = sum_k x[i,k] * W[j,k]
    # Need b[k_idx, col_idx] = W[col_idx, k_idx], i.e. W transposed
    b = tl.load(W + cols[None, :] * K + cols[:, None])
    acc = tl.dot(a, b)
    bias = tl.load(Bias + cols)
    acc += bias[None, :]
    s = acc / (1.0 + tl.exp(-acc))
    result = tl.exp(s) - 1.0
    tl.store(Out + rows[:, None] * K + cols[None, :], result, mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        n_rows = x.shape[0]
        k = x.shape[1]
        out = torch.empty_like(x)
        BM = 32
        grid = ((n_rows + BM - 1) // BM,)
        _fused_silu_linear_expm1[grid](x, w, b, out, n_rows, k, BM)
        return out
