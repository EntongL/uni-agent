import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, Bias, Out, M, N, K,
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
        x = tl.load(X + (offs_m[:, None] * K) + offs_k[None, :],
                    mask=m_mask[:, None], other=0.0)
        # W is [N, K]; weight row n, col k
        w = tl.load(W + (offs_n[:, None] * K) + offs_k[None, :],
                    mask=n_mask[:, None], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    bias = tl.load(Bias + offs_n, mask=n_mask, other=0.0)
    acc += bias[None, :]
    out = acc.to(Out.dtype.element_ty)
    tl.store(Out + (offs_m[:, None] * N) + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.randn(out_features, in_features)
        self.bias = torch.randn(bias_shape)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_kernel[grid](
            x, self.weight, self.bias, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
