import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_linear_ln_kernel(
    X, W, B, Out,
    M, N, K,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One program handles one row of M and a BLOCK_N-wide tile of the feature dim.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a_ptrs = X + offs_m * K + (k + offs_k)
        w_ptrs = W + (k + offs_k) * N + offs_n
        a = tl.load(a_ptrs)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.sum(a[None, :] * w, axis=1)

    b_ptrs = B + offs_n
    bias = tl.load(b_ptrs, mask=mask_n, other=0.0)
    y = acc + bias

    # LayerNorm over the full feature dim (size N), one row at a time.
    yf = y.to(tl.float32)
    mean = tl.sum(yf, axis=0) / N
    yc = yf - mean
    var = tl.sum(yc * yc, axis=0) / N
    rstd = tl.math.rsqrt(var + eps)
    out = yc * rstd

    o_ptrs = Out + offs_m * N + offs_n
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        x = x.contiguous()
        for layer in self.layers.values():
            M = x.shape[0]
            K = x.shape[1]
            N = layer.weight.shape[0]
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BLOCK_N = min(triton.next_power_of_2(N), 64)
            BLOCK_K = min(triton.next_power_of_2(K), 64)
            grid = (M, triton.cdiv(N, BLOCK_N))
            _fused_linear_ln_kernel[grid](
                x, layer.weight, layer.bias, out,
                M, N, K,
                1e-5,
                BLOCK_M=1,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
            )
            x = out
        return x
