import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out[b, m] = gelu(tanh(x[b,:] @ w[:,m] + bias[m]))
    # w is [N, N] (linear input_features -> input_features), stored row-major [N, N]
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    m_start = pid_m * BLOCK_M
    m_idx = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_idx < N

    # load output row of x: [BLOCK_M] over m; but we compute over k dim
    # x[b, k] @ w[k, m] -> out[b, m]
    # w is [N, N]; w[k, m]
    acc = tl.zeros((BLOCK_M,), dtype=x_ptr.dtype.element_type)
    for k in range(0, N, BLOCK_K):
        k_idx = k + tl.arange(0, BLOCK_K)
        x_val = tl.load(x_ptr + b * N + k_idx)  # [BLOCK_K]
        w_val = tl.load(w_ptr + k_idx * N + m_idx[None, :], mask=m_mask[None, :], other=0.)  # [BLOCK_K, BLOCK_M]
        acc += tl.sum(w_val * x_val[:, None], 0)

    # bias
    bias_val = tl.load(bias_ptr + m_idx, mask=m_mask, other=0.)
    h = acc + bias_val
    # tanh
    exp_h = tl.exp(h)
    exp_mh = tl.exp(-h)
    tanh_val = (exp_h - exp_mh) / (exp_h + exp_mh)
    # gelu: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    c = 0.7978845608028654
    inner = c * (tanh_val + 0.044715 * tanh_val * tanh_val * tanh_val)
    gelu_val = 0.5 * tanh_val * (1 + inner)
    tl.store(out_ptr + b * N + m_idx, gelu_val, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        w = self.linear.weight
        bias = self.linear.bias
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK_M = 64
        BLOCK_K = 64
        BLOCK_N = 128
        grid = (N // BLOCK_M, x.shape[0])
        _linear_tanh_gelu_kernel[grid](x, w, bias, out, N, BLOCK_N, BLOCK_M, BLOCK_K, num_warps=8)
        return out
