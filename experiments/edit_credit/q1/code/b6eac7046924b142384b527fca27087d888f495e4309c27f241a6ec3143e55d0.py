import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_mask_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    silu = x * tl.sigmoid(x)
    result = tl.where(silu != 0.0, silu, 0.0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


@triton.jit
def _linear_kernel(a_ptr, w_ptr, b_ptr, out_ptr, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [N, K] (out_features, in_features)
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out = acc.to(a_ptr.dtype.element_ty)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        # Match nn.Linear default init: kaiming_uniform_(a=sqrt(5)) ->
        # bound = 1/sqrt(fan_in); bias uniform(-bound, bound).
        bound = 1.0 / (in_features ** 0.5)
        self.weight = nn.Parameter(torch.empty(in_features, in_features))
        self.bias = nn.Parameter(torch.empty(in_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = N
        act = torch.empty_like(x)
        _silu_mask_kernel[(M,)](x, act, N, BLOCK=N)
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 16, 32, 32
        grid = ((M + BM - 1) // BM) * ((N + BN - 1) // BN),
        _linear_kernel[grid](act, self.weight, self.bias, out,
                             M, N, K, BM=BM, BN=BN, BK=BK)
        return out
