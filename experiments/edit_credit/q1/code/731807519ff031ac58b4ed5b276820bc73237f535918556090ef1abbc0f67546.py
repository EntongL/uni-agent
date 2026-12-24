import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_silu_linear_expm1(X, W, B, OUT, M, N, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # Faithful mirror of nn.Linear:  y = x @ W^T + b,  W is (out, in)
    # Sequential over K (matches torch matmul / addmm reduction order).
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, N):
        xk = tl.load(X + offs_m * N + k)
        wk = tl.load(W + offs_n * N + k, mask=n_mask, other=0.0)
        acc += xk * wk

    b = tl.load(B + offs_n, mask=n_mask, other=0.0)
    y = acc + b

    silu = y * tl.sigmoid(y)
    out = tl.exp(silu - 1.0)

    tl.store(OUT + offs_m * N + offs_n, out, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        W = self.linear.weight
        B = self.linear.bias
        out = torch.empty_like(x)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        grid = (M, triton.cdiv(N, BLOCK_N))
        _fused_silu_linear_expm1[grid](x, W, B, out, M, N, BLOCK_N=BLOCK_N)
        return out
