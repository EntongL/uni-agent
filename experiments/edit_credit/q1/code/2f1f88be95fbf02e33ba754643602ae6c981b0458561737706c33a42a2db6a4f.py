import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        acc += tl.dot(x, w)
    bias = tl.load(b_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias[None, :]
    silu = acc * tl.sigmoid(acc)
    row_max = tl.max(silu, axis=1)
    tl.store(out_ptr + offs_m, row_max, mask=mask_m)


def _run(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty((M,), device=x.device, dtype=torch.float32)
    grid = (1,)
    _linear_silu_max_kernel[grid](x, w, b, out, M, N, K,
                                  BM=16, BN=64, BK=32)
    return out


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return _run(x, self.linear.weight, self.linear.bias)
