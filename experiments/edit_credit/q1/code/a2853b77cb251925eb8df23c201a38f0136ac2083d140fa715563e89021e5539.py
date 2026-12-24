import torch
import triton
import triton.language as tl


@triton.jit
def _linear_softplus_transpose_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    M, N, K,
    HAS_BIAS,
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
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        k_mask = k_offs < K
        # x: (M, K)
        x = tl.load(
            x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        # w: (N, K)  (nn.Linear weight is (out, in))
        w = tl.load(
            w_ptr + (offs_n[:, None] * K) + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w))

    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc += b[None, :]

    # softplus
    sp = tl.log(1.0 + tl.exp(acc))

    # transpose: out is (N, M), out[n, m] = sp[m, n]
    out_offs = (offs_n[:, None] * M) + offs_m[None, :]
    tl.store(
        out_ptr + out_offs,
        tl.trans(sp),
        mask=n_mask[:, None] & m_mask[None, :],
    )


class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        w = self.linear.weight
        bias = self.linear.bias
        M = x.shape[0]
        N = self.out_features
        K = self.in_features
        out = torch.empty((N, M), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
        _linear_softplus_transpose_kernel[grid](
            x, w, bias, out,
            M, N, K,
            1 if self.has_bias else 0,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
