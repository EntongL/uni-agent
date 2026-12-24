import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_logsoftmax_kernel(
    x_ptr, w_ptr, b_ptr, bias_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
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
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        a = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    # add linear bias
    lin_bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc + lin_bias[None, :]

    # clamp to [0, 1]
    acc = tl.minimum(tl.maximum(acc, 0.0), 1.0)

    # log_softmax over dim=1 (N axis)
    row_max = tl.max(acc, axis=1)
    shifted = acc - row_max[:, None]
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=1)
    log_softmax = shifted - tl.log(sum_exp)[:, None]

    # add model bias
    model_bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    result = log_softmax + model_bias[None, :]

    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias_shape: tuple):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _linear_clamp_logsoftmax_kernel[grid](
            x, self.linear.weight, self.linear.bias, self.bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
