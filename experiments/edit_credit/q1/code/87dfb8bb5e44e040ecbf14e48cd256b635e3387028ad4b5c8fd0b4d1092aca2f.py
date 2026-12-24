import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_logsoftmax_argmax_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # accumulate y = x @ W^T + b  (shape [BLOCK_M, BLOCK_N])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptr + tl.arange(0, BLOCK_N)[None, :] * K + offs_k[:, None],
                    mask=k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    offs_n = tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]

    # log_softmax along dim=1 (N)
    row_max = tl.max(acc, axis=1)
    shifted = acc - row_max[:, None]
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=1)
    log_softmax = shifted - tl.log(sum_exp)[:, None]

    # argmax along dim=1
    max_val = tl.max(log_softmax, axis=1)
    # index of first max
    is_max = (log_softmax == max_val[:, None]) & n_mask[None, :]
    # pick smallest index where is_max is true
    idx = tl.where(is_max, offs_n[None, :], BLOCK_N)
    argmax = tl.min(idx, axis=1)

    tl.store(out_ptr + offs_m, argmax, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.int64)
        w = self.fc.weight
        b = self.fc.bias
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 32
        grid = ((M + BLOCK_M - 1) // BLOCK_M,)
        _linear_logsoftmax_argmax_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
