import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    min_value, lower_triangle,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = out_features // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < batch_size
    n_mask = offs_n < out_features

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, in_features, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < in_features
        a = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # weight is [out_features, in_features]; load w[n, k]
        b = tl.load(w_ptr + offs_n[:, None] * in_features + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    acc = tl.maximum(acc, min_value)
    if lower_triangle:
        tri_mask = offs_m[:, None] >= offs_n[None, :]
        acc = tl.where(tri_mask, acc, 0.0)

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :],
             acc, mask=out_mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out = torch.empty((x.shape[0], weight.shape[0]),
                          dtype=x.dtype, device=x.device)
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out_features = weight.shape[0]
        BM = 16
        BN = 32
        BK = 32
        grid = ((batch_size // BM) * (out_features // BN),)
        _linear_clamp_tril_kernel[grid](
            x, weight, bias, out,
            batch_size, in_features, out_features,
            self.min_value, self.lower_triangle,
            BM=BM, BN=BN, BK=BK,
        )
        return out
