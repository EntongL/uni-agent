import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_tril_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    min_value, lower_triangle,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * 64 + tl.arange(0, 64)
    m_mask = offs_m < batch_size
    n_mask = offs_n < out_features

    acc = tl.zeros((BM, 64), dtype=tl.float32)
    for k0 in range(0, in_features, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < in_features
        x_tile = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[:, None] * in_features + offs_k[None, :],
                         mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    acc = tl.maximum(acc, min_value)
    if lower_triangle:
        acc = tl.where(offs_m[:, None] >= offs_n[None, :], acc, 0.0)

    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :], acc,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, min_value, lower_triangle):
        super().__init__()
        self.min_value = min_value
        self.lower_triangle = lower_triangle
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(x.shape[0], 16), triton.cdiv(w.shape[0], 64))
        _linear_clamp_tril_kernel[grid](
            x, w, b, out,
            x.shape[0], x.shape[1], w.shape[0],
            self.min_value, self.lower_triangle,
            BM=16, BK=64,
        )
        return out
