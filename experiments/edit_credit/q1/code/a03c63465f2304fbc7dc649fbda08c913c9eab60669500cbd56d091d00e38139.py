import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_pow_kernel(
    X, W, B, Out,
    M, N, K,
    exponent, min_value,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_offs = k + offs_k
        k_mask = k_offs < K
        # x is [M, K]; load [BLOCK_M, BLOCK_K]
        x = tl.load(X + offs_m[:, None] * K + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # W is [N, K]; load [BLOCK_N, BLOCK_K]
        w = tl.load(W + offs_n[:, None] * K + k_offs[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))

    # add bias [N]
    b = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc = acc + b[None, :]

    # clamp_min then pow: x^e = exp(e * ln(x)), e is a positive integer
    acc = tl.maximum(acc, min_value)
    acc = tl.exp(exponent * tl.log(acc))

    out_offs = offs_m[:, None] * N + offs_n[None, :]
    tl.store(Out + out_offs, acc.to(Out.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, exponent, min_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.exponent = exponent
        self.min_value = min_value

    def forward(self, x):
        weight = self.linear.weight
        bias = self.linear.bias
        out_dtype = x.dtype
        x32 = x.to(torch.float32)
        w32 = weight.to(torch.float32)
        b32 = bias.to(torch.float32) if bias is not None else None

        M, K = x32.shape
        N = weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=out_dtype)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_clamp_pow_kernel[grid](
            x32, w32, b32, out,
            M, N, K,
            self.exponent, self.min_value,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
