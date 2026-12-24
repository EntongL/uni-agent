import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_mish_hardswish_kernel(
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
        x = tl.load(x_ptr + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + (offs_n[None, :] * K) + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    y = acc + bias[None, :]

    # mish: y * tanh(softplus(y)) = y * tanh(ln(1 + exp(y)))
    softplus = tl.log(1.0 + tl.exp(y))
    mish = y * tl.math.tanh(softplus)

    # hardswish: x * relu6(x + 3) / 6
    hs = mish * tl.maximum(tl.minimum(mish + 3.0, 6.0), 0.0) / 6.0

    out = tl.where(m_mask[:, None] & n_mask[None, :], hs, 0.0)
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear1 = nn.Linear(input_size, hidden_size)

    def forward(self, x):
        w = self.linear1.weight
        b = self.linear1.bias
        out = torch.empty((x.shape[0], self.hidden_size),
                          device=x.device, dtype=torch.float32)
        M, K = x.shape
        N = self.hidden_size
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (((M + BLOCK_M - 1) // BLOCK_M) * ((N + BLOCK_N - 1) // BLOCK_N),)
        _linear_mish_hardswish_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
