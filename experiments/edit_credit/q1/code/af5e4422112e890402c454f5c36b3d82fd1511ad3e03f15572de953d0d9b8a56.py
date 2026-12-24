import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_act_linear_kernel(X, W, Bias, Y, M, K, N,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Y[m, n] = sum_k (hardswish(tanh(X[m, k])) * W[k, n]) + Bias[n]

    X: [M, K] contiguous (shared reference activation input)
    W: [K, N] contiguous (shared reference Linear weight, transposed once)
    Bias: [N] contiguous
    Y: [M, N] contiguous
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # fused pointwise chain in fp32: tanh -> hardswish
        a_t = tl.tanh(a)
        a_hs = tl.maximum(tl.minimum(a_t + 3.0, 6.0), 0.0) * (1.0 / 6.0)
        b = tl.load(W + offs_k[:, None] * N + offs_n[None, :],
                    mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a_hs, b, acc)
    bias = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = in_features
        # Structural mirror of the reference; its state (weight/bias) is the
        # shared reference state the harness populates before forward.
        self.linear = nn.Linear(in_features, in_features)
        self._wt_cache = None

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        # shared reference Linear weight; convert once to contiguous [K, N].
        w_ref = self.linear.weight
        if self._wt_cache is None:
            self._wt_cache = w_ref.t().contiguous()
        wt = self._wt_cache
        bias = self.linear.bias
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, 32), triton.cdiv(N, 32))
        _fused_act_linear_kernel[grid](x, wt, bias, y, M, K, N,
                                       BM=32, BN=32, BK=32)
        return y
