import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # out[m, n] = sum_k x[m,k] * w[n,k]; then triu; then * bias[n]
    # torch.triu on non-square: keeps elements where col >= row in a square sense
    # PyTorch torch.triu(x, diagonal=0) for shape [M, N] keeps entries where
    # n - m >= 0 (i.e. n >= m) when M != N. Actually torch.triu uses column >= row.
    pid = tl.program_id(0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    # load x tile [BM, BK] and w tile [BN, BK]
    rk = tl.arange(0, BK)
    x_val = tl.load(x_ptr + rm[:, None] * K + rk[None, :])
    w_val = tl.load(w_ptr + rn[:, None] * K + rk[None, :])
    result = tl.dot(x_val, tl.trans(w_val))
    # triu mask: keep where n >= m (column index >= row index)
    mask = rn[None, :] >= rm[:, None]
    result = tl.where(mask, result, 0.0)
    # multiply by bias
    bias_val = tl.load(bias_ptr + rn)
    result = result * bias_val[None, :]
    out_mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape[0], self.out_features, device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)
        grid = (1,)
        _triu_matmul_mul_kernel[grid](x, self.weight, self.bias, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
