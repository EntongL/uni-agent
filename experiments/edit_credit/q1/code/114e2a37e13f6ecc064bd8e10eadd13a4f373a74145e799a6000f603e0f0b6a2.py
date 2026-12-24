import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_kernel(X, Out, C, H, W, BLOCK_K: tl.constexpr):
    # X: (B, C, H, W); Out: (B, C*H*W)
    b = tl.program_id(0)
    k0 = tl.program_id(1)
    offs = k0 * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < C * H * W
    c = offs // (H * W)
    hw = offs % (H * W)
    val = tl.load(X + b * C * H * W + c * H * W + hw, mask=mask, other=0.0)
    tl.store(Out + b * C * H * W + offs, val, mask=mask)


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
        b = x.shape[0]
        c = x.shape[1]
        h = x.shape[2]
        w = x.shape[3]
        k = c * h * w
        n = self.out_features

        x2d = torch.empty((b, k), dtype=x.dtype, device=x.device)
        BLOCK_F = 128
        fgrid = (b, triton.cdiv(k, BLOCK_F))
        _flatten_kernel[fgrid](x, x2d, c, h, w, BLOCK_K=BLOCK_F)

        out = torch.empty((b, n), dtype=x.dtype, device=x.device)
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K2 = 64
        grid = (triton.cdiv(b, BLOCK_M) * triton.cdiv(n, BLOCK_N),)
        _linear_kernel[grid](
            x2d, self.linear.weight, self.linear.bias, out,
            b, k, n,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K2,
            HAS_BIAS=self.has_bias,
        )
        return out
