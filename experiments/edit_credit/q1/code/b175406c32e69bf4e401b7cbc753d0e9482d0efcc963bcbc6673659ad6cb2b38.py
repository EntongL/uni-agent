import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_kernel(
    x_ptr, w_ptr, b_ptr, tmp_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x_ptr.dtype.element_ty)
    for k in range(0, K, BLOCK_K):
        x_val = tl.load(x_ptr + (m_start + tl.arange(0, BLOCK_M))[:, None] * K + k + tl.arange(0, BLOCK_K)[None, :])
        # W is [N, K] in memory (PyTorch Linear weight)
        # We need W.T[k, n] = W[n, k] = w_ptr[n * K + k]
        w_val = tl.load(w_ptr + (n_start + tl.arange(0, BLOCK_N))[None, :] * K + k + tl.arange(0, BLOCK_K)[:, None])
        acc += tl.dot(x_val, w_val)
    lin_bias = tl.load(b_ptr + n_start + tl.arange(0, BLOCK_N))
    y = acc + lin_bias[None, :]
    y = tl.minimum(tl.maximum(y, 0.0), 1.0)
    tl.store(tmp_ptr + (m_start + tl.arange(0, BLOCK_M))[:, None] * N + (n_start + tl.arange(0, BLOCK_N))[None, :], y)


@triton.jit
def _logsoftmax_bias_kernel(
    tmp_ptr, bias_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    vals = tl.load(tmp_ptr + row * N + tl.arange(0, BLOCK_N))
    v_max = tl.max(vals, axis=0)
    exp_v = tl.exp(vals - v_max)
    sum_exp = tl.sum(exp_v, axis=0)
    result = tl.log(exp_v / sum_exp) + tl.load(bias_ptr + tl.arange(0, BLOCK_N))
    tl.store(out_ptr + row * N + tl.arange(0, BLOCK_N), result)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias_shape: tuple):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = self.linear.out_features
        K = self.linear.in_features
        tmp = torch.empty(M, N, dtype=x.dtype, device=x.device)
        out = torch.empty(M, N, dtype=x.dtype, device=x.device)
        grid1 = (M // 16, N // 128)
        _linear_clamp_kernel[grid1](
            x, self.linear.weight, self.linear.bias, tmp,
            M, N, K,
            BLOCK_M=16, BLOCK_N=128, BLOCK_K=32,
        )
        grid2 = (M,)
        _logsoftmax_bias_kernel[grid2](
            tmp, self.bias, out,
            N,
            BLOCK_N=512,
        )
        return out
