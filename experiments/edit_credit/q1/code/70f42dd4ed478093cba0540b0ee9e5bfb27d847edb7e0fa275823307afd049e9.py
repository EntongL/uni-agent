import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                            M,
                            N: tl.constexpr, BM: tl.constexpr,
                            HALF: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)

    m_start = pid_m * BM
    m_idx = m_start + tl.arange(0, BM)
    m_mask = m_idx < M

    a_idx = tl.arange(0, HALF)
    b_idx = HALF + tl.arange(0, HALF)

    acc_a = tl.zeros((BM, HALF), dtype=tl.float32)
    acc_b = tl.zeros((BM, HALF), dtype=tl.float32)

    for k_start in range(0, N, BK):
        k_idx = k_start + tl.arange(0, BK)
        k_mask = k_idx < N
        x_tile = tl.load(x_ptr + m_idx[:, None] * N + k_idx[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        x_sin = tl.sin(x_tile)
        w_a = tl.load(weight_ptr + a_idx[None, :] * N + k_idx[:, None],
                      mask=k_mask[:, None], other=0.0)
        w_b = tl.load(weight_ptr + b_idx[None, :] * N + k_idx[:, None],
                      mask=k_mask[:, None], other=0.0)
        acc_a += tl.dot(x_sin, w_a)
        acc_b += tl.dot(x_sin, w_b)

    bias_a = tl.load(bias_ptr + a_idx)
    bias_b = tl.load(bias_ptr + b_idx)
    acc_a += bias_a[None, :]
    acc_b += bias_b[None, :]

    result = acc_a * tl.sigmoid(acc_b)
    tl.store(out_ptr + m_idx[:, None] * HALF + a_idx[None, :],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.dense = nn.Linear(in_features, in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        weight = self.dense.weight
        bias = self.dense.bias
        M = x.shape[0]
        N = self.in_features
        out = torch.empty((M, N // 2), device=x.device, dtype=x.dtype)

        BM = 64
        BK = 32
        grid = (M // BM,)
        _sin_linear_glu_kernel[grid](
            x, weight, bias, out, M,
            N=N, BM=BM, HALF=N // 2, BK=BK,
            num_warps=4,
        )
        return out
