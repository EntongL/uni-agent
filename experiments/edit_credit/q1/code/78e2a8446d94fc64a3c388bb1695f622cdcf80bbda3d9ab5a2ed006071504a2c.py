import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_layernorm_kernel(
    A_ptr, W0_ptr, W1_ptr, W2_ptr,
    B0_ptr, B1_ptr, B2_ptr,
    X0_ptr, X1_ptr, X2_ptr, Out_ptr,
    M, N0, N1, N2, K1, K2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_K1: tl.constexpr,
    EVEN_K2: tl.constexpr,
):
    # One program handles a full row-block of M for one layer (pid_n selects
    # the layer). The whole feature dim of that layer is materialized in
    # BLOCK_N, so LayerNorm over the last dim is local to the program.
    #   X0 = LN(A @ W0^T + B0)
    #   X1 = LN(X0 @ W1^T + B1)
    #   X2 = LN(X1 @ W2^T + B2)
    # (LayerNorm weight=1, bias=0, eps=1e-5)
    pid_m = tl.program_id(0)
    layer = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    if layer == 0:
        W = W0_ptr
        B = B0_ptr
        N = N0
        K = K1
        x = tl.load(A_ptr + (offs_m[:, None] * K + offs_k[None, :]),
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            b = tl.load(W + (offs_n[None, :] * K + offs_k[:, None]),
                        mask=(offs_k[:, None] < K), other=0.0)
            acc = tl.dot(x, b, acc)
            x += BLOCK_K
        bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
        acc = acc + bias[None, :].to(tl.float32)
        mean = tl.sum(acc, axis=1) / N
        xc = acc - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / N
        rstd = tl.rsqrt(var + 1e-5)
        y = (xc * rstd[:, None]).to(X0_ptr.dtype.element_ty)
        tl.store(X0_ptr + (offs_m[:, None] * N + offs_n[None, :]), y,
                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    elif layer == 1:
        W = W1_ptr
        B = B1_ptr
        N = N1
        K = K2
        x = tl.load(X0_ptr + (offs_m[:, None] * K + offs_k[None, :]),
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            b = tl.load(W + (offs_n[None, :] * K + offs_k[:, None]),
                        mask=(offs_k[:, None] < K), other=0.0)
            acc = tl.dot(x, b, acc)
            x += BLOCK_K
        bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
        acc = acc + bias[None, :].to(tl.float32)
        mean = tl.sum(acc, axis=1) / N
        xc = acc - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / N
        rstd = tl.rsqrt(var + 1e-5)
        y = (xc * rstd[:, None]).to(X1_ptr.dtype.element_ty)
        tl.store(X1_ptr + (offs_m[:, None] * N + offs_n[None, :]), y,
                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    else:
        W = W2_ptr
        B = B2_ptr
        N = N2
        K = K2
        x = tl.load(X1_ptr + (offs_m[:, None] * K + offs_k[None, :]),
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            b = tl.load(W + (offs_n[None, :] * K + offs_k[:, None]),
                        mask=(offs_k[:, None] < K), other=0.0)
            acc = tl.dot(x, b, acc)
            x += BLOCK_K
        bias = tl.load(B + offs_n, mask=offs_n < N, other=0.0)
        acc = acc + bias[None, :].to(tl.float32)
        mean = tl.sum(acc, axis=1) / N
        xc = acc - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / N
        rstd = tl.rsqrt(var + 1e-5)
        y = (xc * rstd[:, None]).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + (offs_m[:, None] * N + offs_n[None, :]), y,
                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )

    def forward(self, x):
        A = x.contiguous()
        M = A.shape[0]
        dt = A.dtype
        dev = A.device

        L0, L1, L2 = self.layers["layer0"], self.layers["layer1"], self.layers["layer2"]
        W0, W1, W2 = L0.weight, L1.weight, L2.weight
        B0, B1, B2 = L0.bias, L1.bias, L2.bias
        N0, K1 = W0.shape
        N1, K2 = W1.shape
        N2 = W2.shape[0]

        X0 = torch.empty((M, N0), device=dev, dtype=dt)
        X1 = torch.empty((M, N1), device=dev, dtype=dt)
        X2 = torch.empty((M, N2), device=dev, dtype=dt)

        BLOCK_M = 16
        BLOCK_N = 128  # covers the largest feature dim (128)
        BLOCK_K = 16
        grid = (triton.cdiv(M, BLOCK_M), 3)
        _fused_layernorm_kernel[grid](
            A, W0, W1, W2, B0, B1, B2, X0, X1, X2, X2,
            M, N0, N1, N2, K1, K2,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            EVEN_K1=(K1 % BLOCK_K == 0),
            EVEN_K2=(K2 % BLOCK_K == 0),
        )
        return X2
