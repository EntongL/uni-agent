import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_features, out_features,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < batch_size
    n_mask = offs_n < out_features

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_features, BK):
        offs_k = k + tl.arange(0, BK)
        k_mask = offs_k < in_features
        a = tl.load(x_ptr + offs_m[:, None] * in_features + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * in_features + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    result = tl.math.tanh(acc)
    tl.store(out_ptr + offs_m[:, None] * out_features + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _sort_kernel(
    in_ptr, out_ptr, n,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    vals = tl.load(in_ptr + offs, mask=mask, other=float('inf'))
    sorted_vals = tl.sort(vals)
    tl.store(out_ptr + offs, sorted_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias

        batch_size = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features

        y = torch.empty((batch_size, out_features), device=x.device, dtype=torch.float32)

        BM = 32
        BN = 64
        BK = 64
        grid = (batch_size // BM, out_features // BN)
        _linear_tanh_kernel[grid](
            x, w, b, y,
            batch_size, in_features, out_features,
            BM=BM, BN=BN, BK=BK,
            num_warps=8,
        )

        n = batch_size * out_features
        out = torch.empty((n,), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        _sort_kernel[(1,)](
            y, out, n,
            BLOCK=BLOCK,
            num_warps=32,
        )

        return out
