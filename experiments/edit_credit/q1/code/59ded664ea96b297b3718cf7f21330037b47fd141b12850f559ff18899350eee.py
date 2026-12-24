import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_lt_kernel(
    X,            # [M, K]  (in_features contiguous)
    Wt,           # [N, K]  weight pre-transposed, out-major contiguous
    LB,           # [N]     bias vector
    OUT,          # [M, N]  bool result
    M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    wt_ptrs = Wt + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(wt_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BLOCK_K
        wt_ptrs += BLOCK_K

    lb = tl.load(LB + offs_n, mask=n_mask, other=0.0)
    res = acc < lb[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, res, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        weight = self.linear.weight            # [out_features, in_features]
        N = weight.shape[0]
        # The operator is x @ W^T + b; K must equal the number of feature
        # columns the input actually carries (x.shape[-1]).
        K = x.shape[-1]

        x2 = x.contiguous()
        if x2.dim() > 2:
            x2 = x2.view(-1, K)
        M = x2.numel() // K
        x2 = x2.view(M, K)

        Wt = weight.t().contiguous()           # [N, K] out-major

        out = torch.empty((M, N), dtype=torch.bool, device=x2.device)

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _linear_lt_kernel[grid](
            x2, Wt, self.bias, out,
            M, K, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out.view(x.shape)
