import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch, in_features, out_features,
    min_value, lower_triangle,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < batch
    n_mask = offs_n < out_features

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, in_features, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * in_features + offs_k[:, None],
                    mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    acc = tl.maximum(acc, min_value)

    if lower_triangle:
        tri_mask = offs_m[:, None] >= offs_n[None, :]
        acc = tl.where(tri_mask, acc, 0.0)

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :], acc,
             mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=torch.float32)
        BM = 16
        BN = 32
        BK = 32
        grid = (triton.cdiv(x.shape[0], BM), triton.cdiv(self.out_features, BN))
        _linear_clamp_tril_kernel[grid](
            x, w, b, out,
            x.shape[0], self.in_features, self.out_features,
            self.min_value, self.lower_triangle,
            BM=BM, BN=BN, BK=BK,
        )
        return out
