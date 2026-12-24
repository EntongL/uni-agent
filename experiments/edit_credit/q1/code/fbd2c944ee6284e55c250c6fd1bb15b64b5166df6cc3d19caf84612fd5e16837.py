import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    min_value, lower_triangle,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(out_features, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < batch
    n_mask = offs_n < out_features

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, in_features, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < in_features
        x = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w is [out_features, in_features]
        w = tl.load(w_ptr + offs_n[:, None] * in_features + offs_k[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    acc = tl.maximum(acc, min_value)

    if lower_triangle:
        # output is [batch, out_features]; tril keeps row >= col
        tril_mask = offs_m[:, None] >= offs_n[None, :]
        acc = tl.where(tril_mask, acc, 0.0)

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :],
             acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features),
                          dtype=self.linear.weight.dtype, device=x.device)
        batch = x.shape[0]
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 64
        grid = ((batch // BLOCK_M) * (self.out_features // BLOCK_N),)
        _linear_clamp_tril_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            batch, self.in_features, self.out_features,
            self.min_value, self.lower_triangle,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
