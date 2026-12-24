import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_sigmoid_sigmoid_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    N, M,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, M, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < M
        a = tl.load(x_ptr + offs_m[:, None] * M + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    # double sigmoid
    result = tl.sigmoid(result)
    result = tl.sigmoid(result)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        w = self.linear.weight
        bias = self.linear.bias
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_M = 32
        BLOCK_K = 64
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _linear_sigmoid_sigmoid_kernel[grid](
            x, w, bias, out, N, M,
            BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
