import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # x: [M, N], w: [N, N] (nn.Linear weight [out, in]), out: [M, N]
    # out[b, m] = gelu(tanh(sum_k x[b, k] * w[m, k] + bias[m]))
    b_start = tl.program_id(0) * BLOCK_M
    m_start = tl.program_id(1) * BLOCK_N

    b_idx = b_start + tl.arange(0, BLOCK_M)
    m_idx = m_start + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, N, BLOCK_K):
        k_idx = k + tl.arange(0, BLOCK_K)
        x_val = tl.load(x_ptr + b_idx[:, None] * N + k_idx[None, :])
        w_val = tl.load(w_ptr + m_idx[:, None] * N + k_idx[None, :])
        acc += x_val.to(tl.float32) @ tl.trans(w_val.to(tl.float32))

    bias_val = tl.load(bias_ptr + m_idx)
    h = acc + bias_val[None, :].to(tl.float32)
    tanh_val = tl.math.tanh(h)
    c = 0.7978845608028654
    inner = c * (tanh_val + 0.044715 * tanh_val * tanh_val * tanh_val)
    gelu_val = 0.5 * tanh_val * (1 + tl.math.tanh(inner))
    tl.store(out_ptr + b_idx[:, None] * N + m_idx[None, :], gelu_val)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        w = self.linear.weight
        bias = self.linear.bias
        out = torch.empty_like(x)
        M = x.shape[0]
        N = x.shape[-1]
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (M // BLOCK_M, N // BLOCK_N)
        _linear_tanh_gelu_kernel[grid](x, w, bias, out, N, BLOCK_M, BLOCK_N, BLOCK_K, num_warps=4)
        return out
