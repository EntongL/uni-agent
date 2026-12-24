import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_logsoftmax_sigmoid_hardsigmoid_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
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
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # log_softmax along dim=1 (N)
    row_max = tl.max(acc, axis=1)
    shifted = acc - row_max[:, None]
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=1)
    log_softmax = shifted - tl.log(sum_exp[:, None])

    # sigmoid
    sig = tl.sigmoid(log_softmax)
    # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
    hard = tl.minimum(tl.maximum(sig / 6.0 + 0.5, 0.0), 1.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], hard,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        x = x.contiguous()
        w = self.fc1.weight
        b = self.fc1.bias
        M, K = x.shape
        N = self.fc1.out_features
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_logsoftmax_sigmoid_hardsigmoid_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
