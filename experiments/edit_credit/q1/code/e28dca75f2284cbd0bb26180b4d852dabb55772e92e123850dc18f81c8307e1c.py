import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    m_start = pid_m * BLOCK_M
    m_idx = m_start + tl.arange(0, BLOCK_M)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, N, BLOCK_K):
        k_idx = k + tl.arange(0, BLOCK_K)
        x_val = tl.load(x_ptr + b * N + k_idx)
        # Try: W stored as [in, out], so W[k, m]
        w_val = tl.load(w_ptr + k_idx * N + m_idx)
        acc += tl.sum(w_val.to(tl.float32) * x_val.to(tl.float32)[None, :], 0)

    bias_val = tl.load(bias_ptr + m_idx)
    h = acc + bias_val.to(tl.float32)
    tanh_val = tl.math.tanh(h)
    c = 0.7978845608028654
    inner = c * (tanh_val + 0.044715 * tanh_val * tanh_val * tanh_val)
    gelu_val = 0.5 * tanh_val * (1 + tl.math.tanh(inner))
    tl.store(out_ptr + b * N + m_idx, gelu_val)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        w = self.linear.weight
        bias = self.linear.bias
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK_M = 32
        BLOCK_K = 32
        grid = (N // BLOCK_M, x.shape[0])
        _linear_tanh_gelu_kernel[grid](x, w, bias, out, N, BLOCK_M, BLOCK_K, num_warps=4)
        return out
