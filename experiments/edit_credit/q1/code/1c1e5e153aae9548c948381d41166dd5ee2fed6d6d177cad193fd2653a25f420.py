import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N,  # in_features
    M,  # out_features
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    # x is [N], w is [M, N] (nn.Linear weight), bias is [M]
    # out[row, m] = sigmoid(sigmoid(sum_n x[n] * w[m, n] + bias[m]))
    n_mask = tl.arange(0, BLOCK_N) < N
    x = tl.load(x_ptr + tl.arange(0, BLOCK_N), mask=n_mask, other=0.0)
    m_offsets = tl.arange(0, BLOCK_M)
    m_mask = m_offsets < M
    # load weight tile [BLOCK_M, BLOCK_N]
    w = tl.load(w_ptr + m_offsets[:, None] * N + tl.arange(0, BLOCK_N)[None, :],
                mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    # elementwise multiply and sum over N
    prod = w * x[None, :]
    val = tl.sum(prod, axis=1)  # [BLOCK_M]
    bias = tl.load(bias_ptr + m_offsets, mask=m_mask, other=0.0)
    val = val + bias
    s1 = tl.sigmoid(val)
    s2 = tl.sigmoid(s1)
    tl.store(out_ptr + row * M + m_offsets, s2, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        BLOCK_M = 512
        BLOCK_N = 1024
        grid = (x.shape[0],)
        _linear_sigmoid_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            self.in_features, self.out_features,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M,
        )
        return out
