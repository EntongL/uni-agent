import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_bias_kernel(
    x_ptr, w_ptr, lb_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K] (out_features, in_features)
        w = tl.load(w_ptr + (offs_n[:, None] * K) + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    lin_bias = tl.load(lb_ptr + offs_n, mask=n_mask, other=0.0)
    extra_bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += (lin_bias + extra_bias)[None, :]

    out = acc.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        w = self.linear.weight
        lin_bias = self.linear.bias
        b = self.bias
        out = torch.empty((x.shape[0], self.out_features),
                          device=x.device, dtype=x.dtype)
        M, K = x.shape[0], self.in_features
        N = self.out_features
        BM, BN, BK = 32, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_bias_kernel[grid](
            x, w, lin_bias, b, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
