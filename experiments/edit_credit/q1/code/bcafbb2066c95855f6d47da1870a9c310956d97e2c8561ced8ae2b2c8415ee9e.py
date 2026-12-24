import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_add_kernel(
    x_ptr, weight_ptr, lin_bias_ptr, extra_bias_ptr, out_ptr,
    M, K, N,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = rm < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        rk = k * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(weight_ptr + rn[:, None] * K + rk[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    # add linear bias
    lin_bias = tl.load(lin_bias_ptr + rn)
    result = acc + lin_bias[None, :]

    # GELU (tanh approximation, matching PyTorch default)
    inner = 0.7978845608028654 * (result + 0.044715 * result * result * result)
    gelu_out = 0.5 * result * (1.0 + tl.math.tanh(inner))

    # add extra bias
    extra_bias = tl.load(extra_bias_ptr + rn)
    final = gelu_out + extra_bias[None, :]

    tl.store(out_ptr + rm[:, None] * N + rn[None, :], final.to(out_ptr.dtype), mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self.out_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_K = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_gelu_add_kernel[grid](x, self.linear.weight, self.linear.bias, self.bias, out,
                                      M, K, N,
                                      BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
