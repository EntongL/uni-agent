import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_kernel(X, Out, K, BLOCK_K: tl.constexpr):
    # X: (B, K) contiguous; Out: (B, K)
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X + row * K + offs, mask=mask, other=0.0)
    tl.store(Out + row * K + offs, x, mask=mask)


@triton.jit
def _linear_kernel(X, W, B, Out, M, K, N,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   HAS_BIAS: tl.constexpr):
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
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W stored as (N, K); load (BLOCK_K, BLOCK_N)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x, w)

    if HAS_BIAS:
        b = tl.load(B + offs_n, mask=n_mask, other=0.0)
        acc += b[None, :]

    out = acc.to(Out.dtype.element_ty)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.reshape(x.shape[0], -1).contiguous()
        m, k = x2d.shape
        n = self.out_features
        out = torch.empty((m, n), dtype=x2d.dtype, device=x2d.device)

        BLOCK_K = 256
        tl.flatten_kernel = _flatten_kernel
        _flatten_kernel[(m,)](x2d, x2d, k, BLOCK_K=BLOCK_K)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K2 = 64
        grid = (triton.cdiv(m, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
        _linear_kernel[grid](
            x2d, self.linear.weight, self.linear.bias, out,
            m, k, n,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K2,
            HAS_BIAS=self.has_bias,
        )
        return out
