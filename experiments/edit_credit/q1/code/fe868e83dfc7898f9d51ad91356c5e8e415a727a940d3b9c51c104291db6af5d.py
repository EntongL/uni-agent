import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_silu_max_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                            M, N, K,
                            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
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
        # w is [N, K] (nn.Linear weight), so W[n, k]
        bmat = tl.load(w_ptr + (offs_n[:, None] * K) + offs_k[None, :],
                       mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(bmat))

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    # silu
    y = acc * tl.sigmoid(acc)
    # row max over N
    row_max = tl.max(y, axis=1)
    tl.store(out_ptr + offs_m, row_max, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        w = self.linear.weight
        b = self.linear.bias
        out = torch.empty((M,), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = ((M // BLOCK_M) * ((N + BLOCK_N - 1) // BLOCK_N),)
        _linear_silu_max_kernel[grid](x, w, b, out, M, N, K,
                                      BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
